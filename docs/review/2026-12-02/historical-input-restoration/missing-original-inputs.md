# Original inputs still required by historical tests

The full USD-M verification and the hosted provenance checkpoint report the
same eight original-input failures. All four individually identified files
are absent at their original paths in the local Git history. An offline
search examined 40,291 objects reachable from local refs and the original
historical test revision. It checked the SHA-256 of every blob matching the
specified byte lengths and found no matching copy. The search receipt has
SHA-256 `f7529b8159509756fe0d3daf6d3e5fa5a64a010723473b3ade181eb5993c8ab1`.
[Hosted test summary](review.md) · [Full local verification](../binance-owned-usdm-observations/evidence.json)

The December 2 GitHub artifact inventory contained 29 `coverage-html`
artifacts. The active upload step records coverage and test summaries. The
advertised repository refs contain `main` and dependency update branches.
There was no additional data archive in those inventories.
[GitHub artifact inventory](https://api.github.com/repos/strmt7/simple_ai_trading/actions/artifacts?per_page=100)

The follow-up checked all 40,500 Git objects available locally, including
unreachable objects. One blob had a matching length and its hash differed.
The object inventory receipt has SHA-256
`1ab122ef27de2dfc1e60416f0d129d50bf9ecd6ec488f1d71883945f80ed4f74`.
GitHub returned zero commits for the four file paths and the book snapshot
directory at `35c5202`. The five path queries returned HTTP 200. Their
receipt has SHA-256
`f93e8b9a541a2800b7fdeb9faf3fa1498fd9c5e5c79fc92785c663157674a42c`.
A scan of 2,669 files under `data` and `docs/model-research` found zero
files with a matching length and zero `bookTicker-*.json` snapshots.

| Original ignored path | Bytes | Required SHA-256 | Checks affected |
| --- | ---: | --- | --- |
| `data/binance-commodity-option-perpetual-lower-bound-v1/raw/options-all-tickers.raw` | 610,770 | `ae550eff1af3dce6738f410916f1ac07315a2ef2afa661af11eec4e56b756dbc` | Retained option lower bound and conversion prefilters v1 and v2. |
| `data/binance-commodity-option-perpetual-lower-bound-v1/raw/futures-all-premium-index.raw` | 195,202 | `0c2feb28ca24c0aba7063b20fe9fdc66e17afb4156173de21e3e58ce75197ad9` | Funding estimate reconstruction. |
| `data/binance-bstock-reference-parity-v1/raw/bstock-token-list.raw` | 14,678 | `4a5316cca64664312c93ec4e28706bcc641b43f0c686123b14981f75017d07c3` | TSM bStock dividend lineage. |
| `data/polymarket-holding-yield-v3/raw/market-876506d8b2bd7a0d3fa4fe18c024eee6e1dd81ee24c26795dadd6cfe4a7b5d0d.raw` | 8,475 | `9dd1120926079237756d69a3f6181a1b85267757310485acd51b6d2d87d70a73` | Retained Polymarket multi-event reconstruction. |

EURI and TUSD both require the original 60 `bookTicker-*.json` snapshots from
`data/edge-research/binance-indirect-internal-conversion-screen-v1/raw`. The
verified checkout found zero of the 60. Recover the whole original sequence
and its journal or receipt index together. The original parent result and
both child bindings must agree before the snapshots can qualify.
[Parent result](../../../model-research/action-value/binance-indirect-internal-conversion-screen-v1-2026-08-29.json) · [EURI check](../../../../tests/test_binance_euri_redemption_parity_artifact.py) · [TUSD check](../../../../tests/test_binance_tusd_redemption_parity_candidate.py)

1. Locate the original copies or an exact publication sidecar through the
   existing research receipt. Confirm its custody and study scope.
2. Compare byte count and SHA-256 before placing a file at its original local
   path. For the book series, validate provenance, sequence and count for
   all 60 snapshots before running either test. Keep conflicting local bytes
   available for adjudication.
3. Run `uv run --no-sync python -m tools.prepare_test_history` and rerun the
   affected checks with the recovered originals. Compare the next full-test
   failure-case digest and retain the original receipts and logs.

[Option and premium receipts](../../../model-research/action-value/binance-commodity-option-perpetual-lower-bound-v1-2026-08-27.json) · [bStock receipt](../../../model-research/action-value/binance-bstock-reference-parity-v1-2026-08-26.json) · [Polymarket receipt](../../../model-research/polymarket/complete-set-holding-yield-reconciliation-v3-2026-08-26.json)

## Local CPU integration checkpoint

The local Python 3.13 run at `99c0b969c720812d0d1e97fe2f7137b154e813a3`
covered 12,256 tests in eight sequential groups. The scope excluded eight
dedicated accelerator and cybersecurity test files. It reported 12,168
passes, 80 skips, zero errors and the same eight historical failures.
The failed-case SHA-256 stayed
`5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7`.

A local lexical-cache group lacked its required disk headroom on the first
attempt. Completed scratch test copies were removed while retaining their
package artifacts and reports. The affected group was rerun on the same
source tree with more than 512 MiB available. The final group results
retained the original-input failures.

The follow-up inventory checked 257,620 files across verification scratch
directories and a prior candidate checkout. It excluded repository
object stores, installed dependencies and provider caches. It found
zero files with the four expected byte lengths and zero named book
snapshots. The scan receipt SHA-256 is
`7336453328bf4197c9b8097a19c55d6c67b760b3f7b134a367bb1d523e617e26`.

The December 4 follow-up at `9c5946cac7d58b5aa6ed8a56582fca487cb0067a` ran
12,336 cases from the same 1,012 tracked test files in eight groups. It
reported 12,248 passes, 80 skips, zero errors and the same eight failed
case identities. The combined JUnit receipt SHA-256 was
`ae7dd8f6e125b000547757d4c19d4c181a23d0fc6acf9c45b357ba39e4d56d9d`.
Locked Python 3.11.18 also parsed all 2,217 tracked Python files at that
revision. Hosted Linux at `686064bd` reported 12,206 passes, 99 skips,
zero errors and the same eight failed case identities.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47293233255/job/144909590785)

The later `9fca8f286487e9bce66f9480c940b5923b2ccf03` CPU run collected 12,382
cases from the same 1,012 tracked test files. All eight groups completed
with 12,294 passes, 80 skips, zero errors and the same eight failed case
identities. The combined JUnit receipt SHA-256 was
`b8adf8fa7a3af652c68794929c7c06a85c02b39219366dc56c0eb291ddbc4230`.
The ordered path and content inventory for all 2,218 Python files parsed
with Python 3.11.18 has SHA-256
`7a4b7afa5c51dd6f11e1cb56c48c2f12af0127d76af3b80da37181b78424ee49`.
The top-level import edge inventory has SHA-256
`b000a9401e88a60e1a5b30c4a8167d59748104fa17bcf96921d5578d9ec751ec`.

The `fb22b44050c05ac2936a241481dbc64f493ad5ac` CPU checkpoint completed all
12,425 cases from the same 1,012 tracked test files. It reported 12,337
passes, 80 skips, eight matching original-input failures and zero errors.
The combined JUnit receipt SHA-256 was
`fe318aa08a92b785078e5ed27ef304ab7e338ca1b7e9eb7d09ca9aadc3ec14d2`.
The original-input identities retained their previous digest.

CPython 3.11.18 compiled all 2,218 tracked Python files at that revision.
The ordered path and content inventory has SHA-256
`ab340e0be57c98aba9960049943e2f227f3f0ed7df6763d4d750e6cbbdc30691`.
The 615 application modules had 2,418 direct local import edges, zero
unresolved targets and zero cycles. The ordered edge SHA-256 was
`17b924f13c7a1ac24ccd89c1ba3cfd7305c7546bddf9ecf18b609b2f5967f496`.

The `5ed137d9751a2b148ada649d786d6b92d84d4b2f` CPU checkpoint completed
12,463 cases from the same 1,012 tracked test files in eight groups. It
reported 12,375 passes, 80 skips, eight matching original-input failures
and zero errors. The combined JUnit receipt SHA-256 was
`7faf0248e9cfcfb3af3b3c3355daea5ce7f2b0669fc5abb9fbf746c04adf6d90`.
The original-input identities retained their previous digest.

CPython 3.11.18 compiled all 2,218 tracked Python files at that revision.
The ordered path and content inventory has SHA-256
`7ba0b6feef2056f887df87fceb2290aaa4a1ce485e0be62503569912685c5a6c`.
The 615 application modules had 2,419 direct local import edges, zero
unresolved targets and zero cycles. The ordered edge SHA-256 was
`9e9edf4955aeb3a16c79981d2891fbf40ea1b010a5ca0db931ec6cf69013cc7b`.

The `bf325e27cd86707c93aa81f91eaed6a2221c64d4` CPU checkpoint completed
12,497 cases from the same 1,012 tracked test files in eight groups. It
reported 12,409 passes, 80 skips, eight matching original-input failures
and zero errors. The combined JUnit receipt SHA-256 was
`dfb73fbe50a6bfec063d2b477baa371d3ec31fe39cace927a69655c2a8f73273`.
Each failed case matched the previous checkpoint's module and test name.

CPython 3.11.18 compiled all 2,218 tracked Python files at that revision.
The ordered path and content inventory has SHA-256
`ef864c730fdd4460a47526563807f2ea57974890d5b85cac1c6f663ec8c9cea4`.
The 615 application modules had 2,421 direct local import edges, zero
unresolved targets and zero cycles. The ordered edge SHA-256 was
`e609012483c40e15b62b49960a57be09c231bd182d7dceddca570519b1b28e5c`.

The hosted Linux job for `5ed137d9` reported 12,408 passes, 98 skips, eight
matching failures and zero errors in its pytest progress. Each of the
eight reported identities matched the local JUnit. The changed-line job
covered all five measured lines. The Windows native and installed wheel
smoke jobs passed on the same revision.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47325052307/job/145021173718)

## CPU verification after the market data refactor

The local Python 3.13 run at `01d99cfacde0fc0414ef05bc7eb3fb06c7e4ca02`
completed all 12,556 selected cases in eight groups. Following the
capacity retry, the run recorded 12,467 passes, 80 skips, nine failures
and zero errors.
Eight exact case identities matched the earlier missing-input checkpoint.
The other failure was the Polymarket import map requiring the earlier
dependency set after parser extraction. The three generated native
metadata cases from the previous checkpoint passed.
[Venue import contract verification](../runtime-architecture/review.md#verify-the-venue-import-map-and-cache-test-capacity)

The first attempt included six lexical-cache failures because its
filesystem had less than the required 512 MiB available. Completed
synthetic fixtures were archived and compared byte-for-byte, freeing
206 MiB. All 17 lexical-cache tests passed in isolation afterward. The
affected integrated group was rerun on the same pinned tree while the
seven verified group reports were retained. This group finished with
1,682 passes, 13 skips and zero failures or errors.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit before capacity retry | `1213641c075ec5004ea71c818b833495383adb2edfbba041061f76ede163ca5a` |
| Combined JUnit after capacity retry | `a42d670d419ebec23e00333dc1f71ec42717d3c2dfc0fe7455a02ab8ec959723` |
| Outcome summary after capacity retry | `bb25a02856fb4a57789d8e0611848a07a06e3c9acb2b45c0d4272d8b8d4378ab` |
| Group three JUnit after capacity retry | `8c81e481fd6f777713161ee09723afc705e9fe36bb71d2f90ef52a594378b5de` |
| Byte-compared synthetic fixture archive | `52dd514a8bd9a097407a61000d90dcaec5f7f5b9ac7acd08962a1c118a73b2e3` |

Locked Python 3.11.18 compiled all 2,220 tracked Python files,
covering 1,084,579 source lines. The top-level import inventory covered
617 application modules and 2,433 local dependency edges. It found
zero unresolved local targets or cycles.

| Static evidence | SHA-256 |
| --- | --- |
| Ordered Python source manifest | `d25c21dfc3a59a32a304ca7ac9a4e65849a673d0d41f5e3a5b00e4ca2da9c0b1` |
| Ordered eager local import edges | `07e3517ca247e930e52bb6ba4ceffbadfc8de6ed54f982f1d7bfadec7d89ae2a` |
| Public function and method documentation inventory | `225a5b6572605945de306dd9ac0bf4bc26690653323429cdfc5b9df7f445c85a` |

## CPU verification after the snapshot refactor

The local Python 3.13 run at `68b69f3161416fa6578ca9d32b7615bd618ee805`
completed all 12,590 selected cases in 8 groups. It recorded
12,502 passes, 80 skips, eight failures and zero errors. The failing
case identities match the original-input checkpoint, including the
shared Polymarket snapshot population. The venue import map and
lexical-cache tests passed in this run.

The pinned source tree is `0663521f1700c5ced148197db377b1eb62e88904`.
Locked Python 3.11.18 compiled all 2,220 tracked Python files,
covering 1,085,326 source lines. The top-level import inventory covered
617 modules and 2,434 local edges, with zero unresolved local
targets or cycles. The documentation inventory is a section count.
Detailed caller review remains part of the implementation guide.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `d0b2192f41c0e14af2735489e81d068e8e276c3e4d235a51da6da82fa53a0fa3` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome summary | `ab8f616c8e66e342d9dfb7c882d21e00154839fa6afcbd73573c850c26bee075` |
| Ordered Python source manifest | `7ac2a78ea5be00058375e040d14d3d1d7e734228e80d0f44932d5d284a3d4d71` |
| Ordered eager local import edges | `6578de88ef2de74b87359b45e04ad7391eaeb83be23790abe0ae604d7c1d6052` |
| Public function and method documentation inventory | `c85d72a82931ce73a62823c2e56f734a5e75c7c1c314db4a39d49992158d8ffd` |

The four original source objects and the shared snapshot population
remain required for a clean run.
[Implementation guide](../../../RELEASE_IMPLEMENTATION_GUIDE.md)

## CPU verification after the capital and market boundary refactors

The local Python 3.13 run at `d33c05ac3db474bdb4f4379359ec30237b9cde24`
completed all 12,618 selected cases in 8 groups. It recorded
12,530 passes, 80 skips, eight failures and zero errors. The failing
case identities match the original-input checkpoint, including the
shared Polymarket snapshot population. Archive admission, compact status,
trade tape and exact cash limit regressions passed in this run.

The hosted Linux job for `68b69f31` recorded 12,535 passes, 99 skips,
eight failures and zero errors. Its failed-case digest matched the local
original-input digest. It covered all 17 changed lines and uploaded the
summary and coverage. The Windows native and installed wheel jobs passed.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47356973430/job/145134384337)

The pinned source tree is `3602aaf3fcc06a5ea3e023596c9e6c8d595aee7f`.
Locked Python 3.11.18 compiled all 2,220 tracked Python files,
covering 1,085,868 source lines. The top-level import inventory covered
617 modules and 2,435 local edges, with zero unresolved local
targets or cycles. The documentation inventory is a section count.
Detailed caller review remains part of the implementation guide.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `4be64e5081649837202de2186c8877442f47d736a031a89234ae06b52dfec35d` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome summary | `88183807d1c1087aaf863e24dead305061440391d1e8a647ac132844dfd8fce4` |
| Ordered Python source manifest | `b2ffe3526f3e0350529b12136786971ebd048728adcaafb830e8ef925064e72f` |
| Ordered eager local import edges | `298e2713e31b54277cd1695b064253fc1848e908816e16bed1464257bbd1c7a6` |
| Public function and method documentation inventory | `1a8e296f4a316131c50b3caaff304eb6b6ea5a320c59a2f96ae825e83c35814d` |

The four original source objects and the shared snapshot population
remain required for a clean run.
[Implementation guide](../../../RELEASE_IMPLEMENTATION_GUIDE.md)

## CPU verification after the native settings and Polymarket refactors

The local Python 3.13 run at `0ba9c04146c8cb6df9f92a241cdbdf4957c85fc4`
completed 12,639 selected cases in 8 groups.
It recorded 12,550 passes, 80 skips,
9 failures and 0 errors. Eight failing case
identities matched the original-input checkpoint. The other failure was a
Windows source assertion that still expected a comparison moved into the
portable settings presentation helper. The revised assertion follows
the real callback into that helper and passes in the focused source and
locked Python suites.
[Native settings validation](../runtime-architecture/review.md#preserve-windows-settings-edits-during-a-workflow)

The hosted Windows native and Python 3.14 locked wheel smoke jobs passed
at `ccc3fb0d`. The current local findings still require the four exact
source objects and shared snapshot population before release acceptance.
[Hosted Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/47371040438/job/145175901378) · [Hosted wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47371040438/job/145175902104)

Locked Python 3.11.18 compiled 2,220 tracked
Python files with 1,086,384 lines.
The direct local import inventory covered 617
application modules and 2,435 edges, with zero
unresolved targets and cycles.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `02a37ee49ed28502759a7780b340a1280bd63d6af37b262d57e1849933b8a618` |
| Exact original-input case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| All failed case identities | `4819b6df2f9b7a015be5d34932e558a3ca4567d1a58c43f331c04e7501899687` |
| Reconciled outcome receipt | `368a88f2832a3ce7c52a8497f4e1e733570d4becaa407a285255ead868465721` |
| Ordered Python source manifest | `9198040a2379ca7c255ee2cec2c7094e9569e853de706c4f91625d807e4446f2` |
| Ordered eager local import edges | `298e2713e31b54277cd1695b064253fc1848e908816e16bed1464257bbd1c7a6` |
| Public function and method documentation inventory | `b851e1e64f59663d8607992c140fb1da454c10b560201cec15ba98b87dfad1cd` |

## CPU verification after candle and background sync refactors

The local Python 3.13 run at `7e1fbe7c264d868ea3d5b21c73664f96226fbbca`
completed 12,654 selected cases in 8 groups.
It recorded 12,566 passes, 80 skips,
8 original-input failures and 0 errors.
The Windows integration assertion passed. The failing case identities
match the original-input checkpoint.

The hosted Python 3.14 locked wheel smoke passed. The hosted Windows
run built the native application and timed out during its operator control
smoke. The submitted settings reconciliation repair has separate source
and portable verification.
[Hosted wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47377016276/job/145201814146) · [Native settings validation](../runtime-architecture/review.md#reconcile-submitted-windows-settings-while-retaining-newer-edits)

Locked Python 3.11.18 compiled 2,220 Python files
with 1,086,794 total lines. The eager import inventory
covered 617 application modules and
2,435 local edges, with zero unresolved local
targets or cycles.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `22c50999ade985a8bb597b3cb9b067e5ac7f311b4f231e197afd950b59bc27ac` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `87af18d55614eca5d8eb9bfa5a5ed35a24dcedc31ff9e32976cb3650469da984` |
| Ordered Python source manifest | `6b803659bfd02ef7d6d529ed1399895e5e9d8e721723bc26356d9542a8de0949` |
| Ordered eager local import edges | `298e2713e31b54277cd1695b064253fc1848e908816e16bed1464257bbd1c7a6` |
| Public function and method documentation inventory | `06ef920bb575baa249474b78596d08a7a8ac90783dac068d38c4425103a37548` |

## CPU verification after candle planning and operator refactors

Source Python 3.13 at `1d87f943f87032e3cea9cac2b2d15c342ba0e567`
completed 12,664 selected cases across 1,012 paths and eight groups.
It recorded 12,576 passes, 80 skips, eight original-input failures and
zero errors. The identities of the eight failures match the earlier
checkpoint. The generated Windows command contract also matched.
[Commit](https://github.com/strmt7/simple_ai_trading/commit/1d87f943f87032e3cea9cac2b2d15c342ba0e567)

The hosted Windows native UI and recovery job and the locked wheel smoke
passed for the same commit. The previous native settings repair
`3890098e` completed hosted Linux verification with 12,599 passes, 99
skips, the same eight failed case identities and zero errors.
[Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/47387449458/job/145241194018) · [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47387449458/job/145241194494) · [Hosted Linux summary](https://github.com/strmt7/simple_ai_trading/actions/runs/47381160789/job/145223455680)

Locked Python 3.11.18 compiled 2,220 files containing 1,087,274 lines.
The eager import inventory covered 617 application modules and 2,436
local edges with zero unresolved targets or cycles.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `065c9c06130751a756079fc8fa7c479913a32a36363e049aded04e000c6a7719` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `cff59f2a88db5a62296eca4edcc98a44038691e3966c93efd9b1b86d45088ad4` |
| Ordered Python source manifest | `87a9feeb012345eba988d59ec3c79b479599d5a79c32ec3a73f6a34e759ee288` |
| Ordered eager local import edges | `ff3132b45878a0a64a92524d32ee73ee065039d117a6838dcb9a8ff8def8ef5e` |
| Public function and method documentation inventory | `96802597ce666d49c1724441761cf28351d7999b306457511a34569ca4cf0195` |

## CPU verification after backtest and paper accounting refactors

Source Python 3.13 at `9624c6c6fc52e0ccd5f656750b22a7d8e68d4f36`
completed 12,689 cases across 1,012 paths and eight groups. It recorded
12,601 passes, 80 skips, eight original-input failures and zero errors.
The eight failed case identities match the preceding checkpoint and the
generated Windows command contract matched.
[Commit](https://github.com/strmt7/simple_ai_trading/commit/9624c6c6fc52e0ccd5f656750b22a7d8e68d4f36)

The hosted Windows native UI and recovery job passed, including the
managed interpreter, portable candidate profile continuity and owned
order recovery. The hosted locked wheel smoke also passed. Hosted Linux
at `1d87f943` completed 12,609 passes, 99 skips, the same eight failed
case identities and zero errors. It measured all eight changed
executable lines.
[Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/47392743966/job/145257940698) · [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47392743966/job/145257940023) · [Hosted Linux summary](https://github.com/strmt7/simple_ai_trading/actions/runs/47387449458/job/145241194299)

Locked Python 3.11.18 compiled 2,220 Python files containing 1,087,898
lines. Its application import inventory counted 617 modules and 2,437
local edges, with zero unresolved targets or cycles.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `2fbc4a30622f59e41a8c9d2cb23280a046e364d87d45c081c33f0b41e32f55d1` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `9f8cf8a88b1ca1e5bf8a9cab0e263aedf15f64e0adf9adae849d6b6eb1d15f08` |
| Ordered Python source manifest | `6ebf53ec5814bec69ed1dfe37d03848a65617ea7e6fb129648c20e3aeaf55d8f` |
| Ordered eager local import edges | `319a9ab5db494fddacc3b50c6b7ea8b009544a696d66eea73482862b365856d0` |
| Public function and method documentation inventory | `17e8349c51cb20e06149bffc5483f29045f7a37ff158d0fa21c05837b9acff38` |

## CPU verification after market data and model fallback refactors

Source Python 3.13 at `009fa697f803042f6f4c2b74356a34000b5d12a6`
completed 12,713 cases across 1,012 paths and eight groups. It recorded
12,625 passes, 80 skips, eight original-input failures and zero errors.
All eight failed identities match the previous checkpoint. The generated
Windows command contract matched.
[Commit](https://github.com/strmt7/simple_ai_trading/commit/009fa697f803042f6f4c2b74356a34000b5d12a6)

Locked Python 3.11.18 compiled 2,220 Python files containing 1,088,415
lines. Its eager application import inventory counted 617 modules and
2,439 local edges with zero unresolved targets or cycles. The public
inventory found 5,011 functions and methods across 610 modules. Of those,
3,245 lacked docstrings, 2,872 with inputs lacked an argument section and
4,158 with an annotated value lacked a return or yield section. Use these
counts to prioritize contract review and track progress while reviewing
behavior and call sites separately.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `fde90f083f4baa6d0093e8502a50b742f1d4625cb487472ff2428de9285e5981` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `7f5ff82754ab5f59136952102af848266208f89d62efd24f82bf7d1eaeeaf83c` |
| Ordered Python source manifest | `d3499c042b77185c76c834787a95b42cda4c36f4d2ab0acfc84f096da19a7431` |
| Ordered eager local import edges | `215983e9d11f27f3a1dc61fbf78e7a6d0a93d3ce9bea78a9a2cba28f9c79534f` |
| Public function and method documentation inventory | `248f609ab769a2659dd5d1969c642f28b79b0a2515608e3ae02ea24d211a3609` |

## CPU verification after model admission and prompt checks

Source Python 3.13 at `91be3cb24e85187b17939f3f57c91d282bfe6ddb`
completed 12,756 cases across 1,012 paths and eight groups. It recorded
12,668 passes, 80 skips, eight original-input failures and zero errors.
The eight failed identities match the preceding checkpoint.
[Commit](https://github.com/strmt7/simple_ai_trading/commit/91be3cb24e85187b17939f3f57c91d282bfe6ddb)

Locked Python 3.11.18 compiled 2,220 Python files containing 1,088,863
lines. Its eager application import inventory counted 617 modules and
2,439 edges with zero unresolved targets or cycles. The public inventory
found 5,011 functions and methods across 610 modules. Of those, 3,243
lacked docstrings, 2,870 with inputs lacked an argument section and
4,157 with an annotated value lacked a return or yield section.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `9fc2a48f9704b28ab0d29b8f291485c83be043c8410722816e52e1267ea26c38` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `796b82c867c5b9f425d03db5ef0d0eb7b114302bd4755ae30cdb415de7942428` |
| Ordered Python source manifest | `4da8d1c3a4fa07f3b5d821fffc52b8cbed4fefa8278458b336b1866cc08d7f66` |
| Ordered eager local import edges | `215983e9d11f27f3a1dc61fbf78e7a6d0a93d3ce9bea78a9a2cba28f9c79534f` |
| Public function and method documentation inventory | `4d860e96097172c887c5e4579c17ef37ba191e359514c46a479789663147eceb` |

## CPU verification after candle and tuning refactors

Source Python 3.13 at `c3ced1251e17b3919a123d9132970f6d0156b27a`
completed 12,804 cases across 1,013 paths and eight groups. It recorded
12,716 passes, 80 skips, eight original-input failures and zero errors.
The eight failed identities match the preceding checkpoint. The suite
added the strategy override test module and retained all previous test
paths. The generated Windows command contract matched.
[Commit](https://github.com/strmt7/simple_ai_trading/commit/c3ced1251e17b3919a123d9132970f6d0156b27a)

Locked Python 3.11.18 compiled 2,221 Python files containing 1,089,508
lines. Its eager application import inventory counted 617 modules and
2,439 edges with zero unresolved targets or cycles. The public
inventory found 5,011 functions and methods across 610 modules. Of those,
3,241 lacked docstrings, 2,864 with inputs lacked an argument section and
4,151 with an annotated value lacked a return or yield section.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `925133c35042a9d5cdcf3d50de8fc880d3036dd6bf4ea53a90b70dd705403033` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `ee87e7219bff84177942a57e34fbb4cf2b94eb7e4f928bebd8159624d92fe3fc` |
| Ordered Python source manifest | `f60ba1b2693f1e88131ce3792372a92d4b1baee09f61d03af45cafc0f7a1ec24` |
| Ordered eager local import edges | `215983e9d11f27f3a1dc61fbf78e7a6d0a93d3ce9bea78a9a2cba28f9c79534f` |
| Public function and method documentation inventory | `af619e2d39b7f58e16d2e50a9ddfbae92fb19e4afb65d6fd9b930ad211fded19` |

## Hosted verification after candle and tuning refactors

GitHub's Linux job for `c3ced1251e17b3919a123d9132970f6d0156b27a`
passed 12,749 tests with 99 skips, eight original-input failures and
zero errors. Its failed-case digest matched the local CPU run and
the preceding hosted checkpoint. All 27 changed executable lines
had coverage. GitHub's native Windows and locked Python 3.14 wheel
jobs passed on the same commit.
[Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47415124872/job/145339811329) · [Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/47415124872/job/145339811992) · [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47415124872/job/145339811951)

| Verification artifact | Value |
| --- | --- |
| Exact failed case identities SHA-256 | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Hosted result artifact | `15890291223` |
| Hosted result artifact SHA-256 | `8c343851213cbb7b91fede5321ea1d9bac4ec63da43683f3d10dc7cd91b9bed7` |

## Hosted verification after shared candle input checks

GitHub's Linux job for `3a40f53be0612c1a026ae44234b825d5b1921884`
passed 12,760 tests with 99 skips, eight original-input failures and
zero errors. Its failed-case identities match the previous hosted run.
All 21 changed executable lines had coverage. The native Windows and
locked Python 3.14 wheel jobs passed on the same commit.
[Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47420982732/job/145355149477) · [Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/47420982732/job/145355148696) · [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47420982732/job/145355154487)

| Verification artifact | Value |
| --- | --- |
| Exact failed case identities SHA-256 | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Hosted result artifact | `15891852687` |
| Hosted result artifact SHA-256 | `34678628596743787e6d9d6a745b27f8e0c57caf528b0e292716704bff30af01` |

## CPU verification after replay and model input checks

Source Python 3.13 at `735709aa8e3c18c55b9c8c082a5f744dac0ec117`
completed 12,838 cases across 1,013 paths and eight groups. It recorded
12,750 passes, 80 skips, eight original-input failures and zero errors.
The eight failed identities match the preceding checkpoint. The test
paths and their order matched the previous run. The generated Windows
command contract matched.
[Commit](https://github.com/strmt7/simple_ai_trading/commit/735709aa8e3c18c55b9c8c082a5f744dac0ec117)

Locked Python 3.11.18 compiled 2,221 Python files containing 1,090,245
lines. Its eager application import inventory counted 617 modules and
2,441 edges with zero unresolved targets or cycles. The public
inventory found 5,013 functions and methods across 610 modules. Of those,
3,234 lacked docstrings, 2,855 with inputs lacked an argument section and
4,142 with an annotated value lacked a return or yield section.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `86ce5c63a46db1c2d80b386da2afb76ac8c0f48c752ed97892fcb58899379780` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `17ca4b360d802878cc17d6b71816938367d257b6995eac4240c4e2a84cb4d094` |
| Ordered Python source manifest | `18991c2519580ba9ad79718fd68762441570162c7b957cc5259194b8dee71063` |
| Ordered eager local import edges | `12a5bfa45a1c32b97ce0a75b1e20b4d8073ff416299c75e47c6fa14666fe2cba` |
| Public function and method documentation inventory | `8840662e3878065f5d4de909a1855677204b4d67184b17adb87ee4b0fc897a4e` |

## CPU verification after replay, profile and feature refactors

Source Python 3.13 at `fa04eafdf01767680e4e5a98648a75c84911cf3e` completed 12,852 cases across
1,013 test paths and eight groups. It recorded 12,764 passes, 80 skips,
eight original-input failures and zero errors. The eight failed test
identities and the ordered test path list match the preceding local
checkpoint. The generated Windows command contract matched.
[Commit](https://github.com/strmt7/simple_ai_trading/commit/fa04eafdf01767680e4e5a98648a75c84911cf3e)

Locked Python 3.11.18 compiled 2,221 files
containing 1,090,572 Python lines. Its eager import
inventory counted 617 application
modules and 2,441 edges with zero unresolved
targets or cycles. The public inventory counted 5,014 functions and
methods across 610 modules. Of those, 3,232 lacked docstrings, 2,853
with inputs lacked an argument section and 4,140 with an annotated
value lacked a return or yield section.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `3795c5995feaba6113fc0cac1588f8a5c7ae646ea7b3773d8b940bf73376c443` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `21902d9309ec1825df34a66d0d44b81ca476b0ec8a5e884c62fb30c7942dc130` |
| Ordered Python source manifest | `08e0cacf817d536e66b2fe04f899507e633908e82145d602aeac71cd2e554f1e` |
| Ordered eager local import edges | `12a5bfa45a1c32b97ce0a75b1e20b4d8073ff416299c75e47c6fa14666fe2cba` |
| Public function and method documentation inventory | `528257f0ec1f02236e833dea50a27560afb8e93675e0fcf893a3d4163696c127` |

## Hosted verification after replay, profile and feature refactors

GitHub's Linux job for `fa04eafdf01767680e4e5a98648a75c84911cf3e`
recorded 12,797 passes, 99 skips, eight original-input failures and
zero errors. The failed identities match the local CPU run. All
16 changed executable lines had coverage. Its locked wheel smoke
passed. The Windows job reached the installed continuity probes and
failed during final scratch removal. The next Windows job completed
that step and the later regression stages.
[Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47428559190/job/145377940003) · [Locked wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47428559190/job/145377940624) · [Windows cleanup verification](../release-distribution-identity/source-parity.md#remove-candidate-installations-after-transient-windows-locks)

| Verification artifact | Value |
| --- | --- |
| Exact failed case identities SHA-256 | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Hosted result artifact | `15894765343` |
| Hosted result artifact SHA-256 | `6076cbe7b784e0c472b6fe41a06f644510d5b34417b3e970b64c035304485443` |

## CPU verification after profile, scoring and candidate cleanup changes

Source Python 3.13 at `5f7cc96c3eac17572045af58cf4ca70bbc2727f5` completed 12,863 cases across
1,013 test paths and eight groups. It recorded 12,775 passes, 80 skips,
eight original-input failures and zero errors. The eight failed identities
and the ordered test paths match the preceding local checkpoint. The
generated Windows command contract matched.
[Commit](https://github.com/strmt7/simple_ai_trading/commit/5f7cc96c3eac17572045af58cf4ca70bbc2727f5)

Locked Python 3.11.18 compiled 2,221 files
containing 1,090,930 Python lines. Its eager import
inventory counted 617 application
modules and 2,441 edges with zero unresolved
targets or cycles. The public inventory counted 5,014 functions and
methods across 610 modules. Of those, 3,222 lacked docstrings, 2,840
with inputs lacked an argument section and 4,122 with an annotated
value lacked a return or yield section.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `bbaa71eba2a00c4e080b18c17b6998ab570d777247a3dcf40972b40481339c34` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `158587bee83e8e6ec8097d778a67f92a34d094b1a03638aac2f9866e5bfe2a08` |
| Ordered Python source manifest | `a4b17054f147bc41b475010a654d7982f6e00d97e3d9e93fc125bc58e515ff01` |
| Ordered eager local import edges | `12a5bfa45a1c32b97ce0a75b1e20b4d8073ff416299c75e47c6fa14666fe2cba` |
| Public function and method documentation inventory | `d92b707a1f4c50bf7d21e0e14e1a862d31a99037c57acfdbb8e1b047d46d59bd` |

## Hosted verification after profile, scoring and candidate cleanup changes

GitHub's Linux job for `5f7cc96c3eac17572045af58cf4ca70bbc2727f5`
recorded 12,808 passes, 99 skips, eight original-input failures and
zero errors. The failed identities match the local CPU run.
All 17 changed application lines measured by that job had coverage.
The native Windows and locked wheel jobs passed on the same commit.
[Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47432780620/job/145392854141) · [Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/47432780620/job/145392854571) · [Locked wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47432780620/job/145392853994)

| Verification artifact | Value |
| --- | --- |
| Exact failed case identities SHA-256 | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Hosted result artifact | `15895198092` |
| Hosted result artifact SHA-256 | `c182d1f715b73530091a6f2e033ec34107c13024e79ce5c47cecefb94ebed385` |

## CPU verification after local operator diagnostic changes

Source Python 3.13 at `6c8d39a90e6e741477b1c8a2951b2626fc8bb76f` completed 12,871 cases across
1,013 test paths and eight groups. It recorded 12,783 passes, 80 skips,
eight original-input failures and zero errors. The eight failed identities
and the ordered test paths match the preceding local checkpoint. The
generated Windows command contract matched.
[Commit](https://github.com/strmt7/simple_ai_trading/commit/6c8d39a90e6e741477b1c8a2951b2626fc8bb76f)

Locked Python 3.11.18 compiled 2,221 files
containing 1,091,307 Python lines. Its eager import
inventory counted 617 application
modules and 2,442 edges with zero unresolved
targets or cycles. The public inventory counted 5,014 functions and
methods across 610 modules. Of those, 3,213 lacked docstrings, 2,826
with inputs lacked an argument section and 4,107 with an annotated
value lacked a return or yield section.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `04ab3ad4ddd873e6d805ace5e0f4d174c0265786cbc5deec794caf588a60d500` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `59a2e5b309a1681f95b4be6e14706ddaae5ffa87dad5f8826b646c71d95151b0` |
| Ordered Python source manifest | `7aab07728b24387727ff1e40ae908cd3584500910f3a5a450202d78374a74f13` |
| Ordered eager local import edges | `f06b93cb3ffece920439c82e10fdc783c53c49162d63c6631dc67763ca2b1c50` |
| Public function and method documentation inventory | `a2e1c447665e09a12bbd7bf25145e8ed188161a160af083bb64c4abf9f452175` |

## Hosted verification after local operator diagnostic changes

Hosted Python 3.12 at `6c8d39a90e6e741477b1c8a2951b2626fc8bb76f`
reported 12,816 passes, 99 skips, the eight known original-input
failures and zero errors. Its failure identity digest matched the local
checkpoint. All 36 changed executable application lines had coverage.
The locked Python 3.14 wheel smoke and native Windows job passed.
[Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47436593801/job/145407699592) · [Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/47436593801/job/145407699548) · [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47436593801/job/145407699003)

| Verification artifact | SHA-256 |
| --- | --- |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Hosted result artifact | `6fe2f746117ab1796763ca9916816ac1af580eb3e152cb6aa6b86499093d9bba` |

[Hosted result artifact](https://github.com/strmt7/simple_ai_trading/actions/runs/47436593801/artifacts/15896813143)

## CPU verification after consistent market health reads

Source Python 3.13 at `e0f9ebaecf275dd721ff16d82d936457450a2e6e`
completed 12,878 cases across 1,013 test paths and eight groups. It
reported 12,790 passes, 80 skips, eight original-input failures and
zero errors. The failed identities and the ordered test paths match
the preceding local checkpoint. The generated Windows command
contract matched the CLI parser.
[Commit](https://github.com/strmt7/simple_ai_trading/commit/e0f9ebaecf275dd721ff16d82d936457450a2e6e)

Locked Python 3.11.18 compiled 2,221 files with 1,091,464 Python
lines. The eager import inventory found 617 application modules
and 2,442 edges with zero unresolved targets or cycles. The public
inventory counted 5,014 functions and methods across 610 modules.
Of these, 3,213 lacked docstrings, 2,824 with inputs lacked an
argument section and 4,105 with an annotated value lacked a return
or yield section.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `ed840ddbb8146234d7645662d41b972f2c3fcc24856b779034bef9a1fd0d81db` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `6ab03822f5fdcd75520309c47a89b9b0b1a51fe8cd6f253879861a5e57a978f1` |
| Ordered Python source manifest | `e294ec43342ce6c5266e93116a0c75903976641bf47254e845d30f0477543f00` |
| Ordered eager local import edges | `f06b93cb3ffece920439c82e10fdc783c53c49162d63c6631dc67763ca2b1c50` |
| Public function and method documentation inventory | `7dcdee9dc905baac6bc4f973ee65d234a2b448220ec297eb1f421b84002ca939` |

## CPU verification after local JSON and feature contract changes

Source Python 3.13 at `27ef66b777669188050a4ae62340d5d3612a68cc`
completed 12,885 cases across 1,013 test paths and eight groups. It
reported 12,797 passes, 80 skips, eight original-input failures and
zero errors. The failed identities and the ordered test paths matched
the preceding local checkpoint. The generated Windows command
contract matched the CLI parser.
[Commit](https://github.com/strmt7/simple_ai_trading/commit/27ef66b777669188050a4ae62340d5d3612a68cc)

Locked Python 3.11.18 compiled 2,222 files with 1,091,588 Python
lines. The eager import inventory found 618 application modules
and 2,443 edges with zero unresolved targets or cycles. The public
inventory counted 5,014 functions and methods across 611 modules.
Of these, 3,213 lacked docstrings, 2,824 with inputs lacked an
argument section and 4,105 with an annotated value lacked a return
or yield section.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `3fe6e00cfaf5b54f11ff8ab75cf8359aa9c71e63fbc74eacc4c3058a66f97c96` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `822ce2134413f09a410667202e8a393624e6ffa72aedcf20f5806873e075b2a7` |
| Ordered Python source manifest | `ba23678db8db5ef66c32b9857b4de5d6ec7405727128057899026a19c785d385` |
| Ordered eager local import edges | `407dfc2a33731320cb5959a1b4f2d1fe25859dc535fdf987303cb6c25ebec551` |
| Public function and method documentation inventory | `c50278a4e5f51effab72f7b5537ed0f78315c91719c0fe3ccc3a51ffc688b108` |

## Hosted verification after consistent market health reads

Hosted Python 3.12 at `e0f9ebaecf275dd721ff16d82d936457450a2e6e`
reported 12,823 passes, 99 skips, eight original-input failures and
zero errors. Its exact failure identity digest matched the local
checkpoint. All 25 changed executable application lines had coverage.
The Python 3.14 locked wheel and native Windows jobs passed.
[Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47440032659/job/145421582614) · [Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/47440032659/job/145421583097) · [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47440032659/job/145421582916)

| Verification artifact | SHA-256 |
| --- | --- |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Hosted result artifact | `7f042b315e071fdb88d7388384476871b691996fa8d6bf77277ec8dc62574ebf` |

[Hosted result artifact](https://github.com/strmt7/simple_ai_trading/actions/runs/47440032659/artifacts/15900856085)

## CPU verification after local report and budget refactors

Source Python 3.13 at `bef3e1108ecec485e3d7e8738dfa9a57bfffc296`
completed 12,904 cases across 1,013 test paths and eight groups. It
reported 12,816 passes, 80 skips, eight original-input failures and
zero errors. The failed identities and the ordered test paths matched
the preceding local checkpoint. The generated Windows command
contract matched the CLI parser.
[Commit](https://github.com/strmt7/simple_ai_trading/commit/bef3e1108ecec485e3d7e8738dfa9a57bfffc296)

Locked Python 3.11.18 compiled 2,222 files with 1,091,760 Python
lines. The eager import inventory found 618 application modules and
2,443 edges with zero unresolved targets or cycles. The public
inventory counted 5,014 functions and methods across 611 modules.
Of these, 3,213 lacked docstrings, 2,824 with inputs lacked an
argument section and 4,105 with an annotated value lacked a return
or yield section.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `c6a8b659adc21b2ce1bbdb2bfbbfc7599feba76e2259469d1a57de9bee0e8d4f` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `75316e54e0ea00aba1ba736aa365fda6da2a1c646d570c8b025e1e6598984586` |
| Ordered Python source manifest | `9cf1bb814041fa6b4de49e003f145ba460ea793358e6dd74041096c1b9fe2126` |
| Ordered eager local import edges | `407dfc2a33731320cb5959a1b4f2d1fe25859dc535fdf987303cb6c25ebec551` |
| Public function and method documentation inventory | `2cdd40847c3c97d7a31bd84602d4eea1b8a059998f12aac0917e82689d5e65f7` |

## Hosted verification after local report and budget refactors

Hosted Python 3.12 at `bef3e1108ecec485e3d7e8738dfa9a57bfffc296`
reported 12,849 passes, 99 skips, eight original-input failures and
zero errors. Its exact failure identity digest matched the local
checkpoint. All 21 measured changed executable application lines had
coverage. The locked wheel and Windows native jobs passed.
[Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47446935032/job/145440164952) · [Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/47446935032/job/145440165218) · [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47446935032/job/145440165307)

| Verification artifact | SHA-256 |
| --- | --- |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Hosted result artifact | `1c268effdfb87491fb7ab9356f7e9d858e4343f56949a1a8bc62d59496b6ca36` |

[Hosted result artifact](https://github.com/strmt7/simple_ai_trading/actions/runs/47446935032/artifacts/15902720466)

## CPU verification after prompt and blueprint refactors

Source Python 3.13 at `46c916584f675f89e328abe361f0a8e55c446742`
completed 12,910 cases across 1,013 test paths and eight groups. It
reported 12,822 passes, 80 skips, eight original-input failures and
zero errors. The failed identities and ordered test paths matched the
preceding local checkpoint. The generated Windows command contract
matched the CLI parser.
[Commit](https://github.com/strmt7/simple_ai_trading/commit/46c916584f675f89e328abe361f0a8e55c446742)

Locked Python 3.11.18 compiled 2,222 files with 1,091,996 Python
lines. The eager import inventory found 618 application modules and
2,443 edges with zero unresolved targets or cycles. The public
inventory counted 5,015 functions and methods across 611 modules.
Of these, 3,204 lacked docstrings, 2,816 with inputs lacked an
argument section and 4,094 with an annotated value lacked a return
or yield section.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `de4968b987cee98c2dfc9fc8c07be9bdf80c114d076a5745fcbe80b78331a85f` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `42526972ffa2bbe4798090c6fa2e47307f04cb9830cefcbf5b01024a159d01f6` |
| Ordered Python source manifest | `1ab819be38e09e0d93322d273cf2f98c8db21793ae50c3f63ad43ce556a249a9` |
| Ordered eager local import edges | `407dfc2a33731320cb5959a1b4f2d1fe25859dc535fdf987303cb6c25ebec551` |
| Public function and method documentation inventory | `b2d6db0e220fd8713ebdf5283addad97dd953eb6d925a24ae08afbb1fc01bbb4` |

## Hosted verification after prompt and blueprint refactors

Hosted Python 3.12 at `46c916584f675f89e328abe361f0a8e55c446742`
reported 12,855 passes, 99 skips, eight original-input failures and
zero errors. Its exact failure identity digest matched the local
checkpoint. All 40 measured changed executable application lines
had coverage. POSIX launchers, the locked wheel and Windows native
checks passed.
[Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47450223114/job/145452086773) · [Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/47450223114/job/145452087262) · [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47450223114/job/145452087171)

| Verification artifact | SHA-256 |
| --- | --- |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Hosted result artifact | `2dcbf842f4df07027b80177e9d905eeabfe744a16808eca861b83120467052bb` |

[Hosted result artifact](https://github.com/strmt7/simple_ai_trading/actions/runs/47450223114/artifacts/15904545990)

## CPU verification after saved artifact and inventory refactors

Source Python 3.13 at `d3f0449db72d34cbb67658e227a2cc8cfe3a320c`
completed 12,917 cases across 1,013 test paths and eight groups. It
reported 12,829 passes, 80 skips, eight original-input failures
and zero errors. The failed identities and ordered test paths
matched the preceding checkpoint. The Windows native command
contract matched the CLI parser.
[Commit](https://github.com/strmt7/simple_ai_trading/commit/d3f0449db72d34cbb67658e227a2cc8cfe3a320c)

Locked Python 3.11.18 compiled 2,222 files with 1,092,274 Python
lines. The eager import inventory found 618 application modules and
2,443 edges with zero unresolved targets or cycles. The two
independent public contract inventories agreed on all 611 application
modules and 5,015 functions and methods. Of these, 3,204 lacked
docstrings, 2,816 with inputs lacked an argument section and 4,094
with an annotated value lacked a return or yield section.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `bc2c6baaefc91ee3e9890372b957a37fb8d5f0a7505b1b8564e6aedf3e4f9b35` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `87a55392e68b82147d184e7360083d4f09f720c77d8c621542d5cb76e9c18fd6` |
| Ordered Python source manifest | `f96b0499b82466522e2f7d1ebac43be9c9b56f52ee02cd9429438017e668bec6` |
| Ordered eager local import edges | `407dfc2a33731320cb5959a1b4f2d1fe25859dc535fdf987303cb6c25ebec551` |
| Public function and method documentation inventory | `b5c86c5b2a3e5a853b42c8d125639896d9750c339c6df087d127f7feb56012bb` |

## CPU verification after operator path and terminal refactors

Source Python 3.13 at `bdd09e0eb4bfbb86ee8c2adb6e8570caf2abf0a7`
completed 12,942 cases across 1,013 test paths and eight groups.
It reported 12,854 passes, 80 skips, eight original-input
failures and zero errors. The failed identities and ordered test
paths matched the preceding checkpoint. The generated Windows
command contract matched the CLI parser.
[Commit](https://github.com/strmt7/simple_ai_trading/commit/bdd09e0eb4bfbb86ee8c2adb6e8570caf2abf0a7)

Locked Python 3.11.18 compiled 2,222 files with 1,092,894 Python
lines. The eager import inventory found 618 application modules
and 2,443 edges with zero unresolved targets or cycles. The two
public inventories agreed on all 611 modules and 5,015 functions
and methods. Of these, 3,178 lacked docstrings, 2,797 with inputs
lacked an argument section and 4,067 with annotated value results
lacked return or yield sections.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `0b133e8e9b06904cda4c1d05aed5a964b28203f944c44c3e6fd6054a6031851a` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `6d274a992cce982a76e41720d0a73638bc04c8a9846bd9c0b73aaa079039f568` |
| Ordered Python source manifest | `589ed6840002174a3d37f0f8806b26a4151420c839d2c039efb175b341a230e1` |
| Ordered eager local import edges | `407dfc2a33731320cb5959a1b4f2d1fe25859dc535fdf987303cb6c25ebec551` |
| Public function and method documentation inventory | `b8ed68e45e4d9288b47755a16a2309b7c27bbb5835e261b761189e30fc3b001b` |

## Hosted verification after saved artifact and inventory refactors

Hosted Python 3.12 at `d3f0449db72d34cbb67658e227a2cc8cfe3a320c`
reported 12,862 passes, 99 skips, eight original-input failures
and zero errors. Its exact failure identity digest matched the
local checkpoint. All seven measured changed application lines
had coverage. The locked wheel job passed. The native Windows job
built the portable package and later hit the clock assertion
recorded in the operator review.
[Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47453076090/job/145463478625) · [Locked wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47453076090/job/145463478193) · [Native test failure](../runtime-architecture/review.md#stabilize-the-hosted-transport-deadline-check)

| Verification artifact | SHA-256 |
| --- | --- |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Hosted result artifact | `e667e28635c42ccbf3997a7dff9ef0683b379084c37015a1c47259e1f2307fa0` |

[Hosted result artifact](https://github.com/strmt7/simple_ai_trading/actions/runs/47453076090/artifacts/15906502497)

## CPU verification after storage and console lifecycle changes

Source Python 3.13 at `124dfa4acca3c16ac9f63120c132ca94d2eef57d`
completed 12,972 cases across 1,013 test paths and eight groups.
It reported 12,884 passes, 80 skips, eight original-input
failures and zero errors. The order of test paths and the eight
failure identities matched the preceding checkpoint. The generated
Windows command contract matched the CLI parser.
[Commit](https://github.com/strmt7/simple_ai_trading/commit/124dfa4acca3c16ac9f63120c132ca94d2eef57d)

The Cloud executor restarted before the final group's result was
written. The runner reused the seven verified group reports and
reran the final group on the original source tree. The combined
report includes that group's completed second attempt.

Locked Python 3.11.18 compiled 2,222 files with 1,093,629 Python
lines. The eager import inventory found 618 application modules
and 2,447 edges with zero unresolved targets or cycles. The public
contract inventory counted 5,020 functions and methods across 611
modules. Of these, 3,117 lacked docstrings, 2,783 with inputs lacked
argument sections and 4,062 with annotated results lacked return
or yield sections.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `9665b6876a8f1079824b4ca9d1faa9343852ba716f34d7ccb5ab5fcb192b5d43` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `f97c2c5aa05950e377aeb1c7878ad72d52353bd7c1a2d27ddf82da3d72afc9f9` |
| Ordered Python source manifest | `1a393fbfaf440822307cfcfdc8d858f9d46ec30e9e76f89b9a7d864e31615b53` |
| Ordered eager local import edges | `26d9cc1d1eb6539e054f0d65ef38dc584c3bb7e69024eed0a5e8c66b0ee7f6d1` |
| Public function and method documentation inventory | `2767cc7ec607925d56e081a9de8b74ab0084272084a5a41bfcbd256fd3978544` |

## Hosted verification after independent validation queues

Hosted Python 3.12 completed the following checkpoints. Both
matched the same eight exact historical-input failures with zero
errors. The native Windows and locked wheel jobs both passed for
both revisions. The job-specific queues allowed the newer Windows
and wheel jobs to progress while the earlier Linux job was active.

| Source revision | Passes | Skips | Failures | Changed lines covered |
| --- | ---: | ---: | ---: | ---: |
| [124dfa4a](https://github.com/strmt7/simple_ai_trading/actions/runs/47458828790/job/145479473686) | 12,917 | 99 | 8 | 144 of 144 |
| [7e95c98d](https://github.com/strmt7/simple_ai_trading/actions/runs/47461709351/job/145488621120) | 12,932 | 99 | 8 | 52 of 52 |

| Verification artifact | SHA-256 |
| --- | --- |
| Exact failed cases for both revisions | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| [124dfa4a hosted coverage](https://github.com/strmt7/simple_ai_trading/actions/runs/47458828790/artifacts/15907074673) | `b7fc501bf76d66683d9275a96b60aeeefc13c3681ce2bcfa35c93b738a5036e3` |
| [7e95c98d hosted coverage](https://github.com/strmt7/simple_ai_trading/actions/runs/47461709351/artifacts/15908159503) | `5d99654f57c765e9c6549cdcb28c7a4263bf51d40c1755eb13b5932b6debfc9a` |

## CPU verification after independent queues and strict observations

Source Python 3.13 at `7e95c98d7ed233135b89f1eb476fc6c9631a5501`
completed 12,987 cases across 1,013 test paths and eight groups.
It reported 12,899 passes, 80 skips, eight original-input failures
and zero errors. The eight exact failed test identities and
ordered test paths matched the preceding checkpoint. The
generated Windows command contract matched the CLI parser.
The runner reused two verified completed groups after a storage
interruption and reran the incomplete third group on the original
tree before completing groups four through eight.

Locked Python 3.11.18 compiled 2,222 files with 1,093,866 Python
lines at `7e95c98d`. The 618 application modules and 2,447
eager local dependency edges had zero unresolved targets and
zero cycles. The public contract inventory counted 5,021 functions
and methods across 611 modules. Of these, 3,117 lacked
docstrings, 2,783 with inputs lacked argument sections and 4,062
with annotated results lacked return or yield sections.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `4c086c086534767bc4931f8b87f12920a4156816556e13a6a6500fbc7c5dfa9a` |
| Exact failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `341dd4bf18f891213f0e003b923ff6ab787e001e040dad0ebef41870321d84bc` |
| Ordered Python source manifest | `c44df6071b797591c885240d2e031b8e0d04f9fa98cae043cc1bebf9269762f3` |
| Ordered eager local import edges | `26d9cc1d1eb6539e054f0d65ef38dc584c3bb7e69024eed0a5e8c66b0ee7f6d1` |
| Public function and method documentation inventory | `7b32e3f146516ac103fd4f7b9d93515f21e9229958e3ec28cc731c1f7481493a` |

## CPU verification after market observation storage contracts

Source Python 3.13 at `268e62ad5f0d5944f9bc58d8d560948a19e36ce5`
completed 13,035 cases across 1,013 test paths and eight groups.
It reported 12,946 passes, 80 skips, nine failures and zero
errors. Eight failures matched the original-input set exactly.
The new failure was
`test_profile_positions_and_reconciliation_share_the_selected_directory`
in the CLI integration suite; the hosted native jobs at both
intermediate revisions reported the same stale fixture failure.
The next candidate's 272-case source, locked and installed wheel
scope includes the corrected fixture and passes it.
[Fixture correction](../runtime-architecture/review.md#rebind-installed-profile-reconciliation-fixtures)

Locked Python 3.11.18 compiled all 2,223 tracked Python files
with 1,095,297 Python lines. The eager import inventory found 619
application modules and 2,455 edges with zero unresolved
targets or cycles. The public contract inventory counted 5,024
functions and methods across 612 modules. Of these, 3,094 lacked
docstrings, 2,771 with inputs lacked argument sections and 4,037
with annotated values lacked return or yield sections.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `b2e62df98580e6b29f29a26ae80434f3f974913df92c549c6202f9fe255a8925` |
| Nine exact failed case identities | `1bf4670f7390748aa66cbe680f43400fbdc9064cea4e170737a69c714e910e66` |
| Reconciled outcome receipt | `2d514b42457f586fc4c9ff7241cd0cf73184634e95c340699ebe83667ab4723c` |
| Ordered Python source manifest | `119f1703e7b1563f68efe2f5cdd1c671ed64a3a0a2ed7ed8e3eb8b8006c10509` |
| Ordered eager local import edges | `6ffb50df33908c99730be6b29951a8e12281fe4f9f5052347356871916690a8b` |
| Public function and method documentation inventory | `c2962d6666633cb4f407dbb53c5e7cd3a1bc2d6250e134724f70037079795734` |

## CPU and native verification after capture catalog and fixture corrections

Source Python 3.13 at `c2dfd65ca4d1a33bf44f7be410289662bab6a641`
completed 13,072 cases across 1,013 paths and eight groups.
It reported 12,984 passes, 80 skips, exactly the eight original-input
failures and zero errors. The stale reconciliation fixture passed;
the failure identity digest matched `7e95c98d`. The hosted native
Windows and locked Python 3.14 wheel jobs both passed, including
the corrected recovery and profile cases. The Ruff check found one
unused typing import, corrected in the next archive planning candidate.
[Native job](https://github.com/strmt7/simple_ai_trading/actions/runs/47494425547/job/145594211775)
· [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47494425547/job/145594211904)

The earlier hosted Python 3.12 checkpoint at `7a5e04a5`
reported 12,943 passes, 99 skips, nine failures and zero errors.
Its only new failure was the corrected reconciliation fixture.
All 87 changed executable application lines had coverage.
The `268e62ad` Linux job was superseded while pending; its full
local CPU result is retained above.
[Hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47492375494/job/145587800552)

Locked Python 3.11.18 compiled 2,223 tracked Python files with
1,096,124 lines at `c2dfd65c`. Its eager import inventory found 619
application modules and 2,453 edges with zero unresolved local
targets or cycles. The public contract inventory counted 5,024
functions and methods across 612 modules. Of these, 3,092 lacked
docstrings, 2,771 with inputs lacked argument sections and 4,034
with annotated results lacked return or yield sections.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `fe1810e21a8ecb66fd8ea6aea24488a34084353ad4b7155c614badb493db4ad6` |
| Exact eight failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `952a10a856130b5194d054eb3afc18a7b17a88ebae97a9a5f2a38036617f2e7f` |
| Ordered Python source manifest | `a3742431442191552148aba2d173a356bae198bcfc38efe3ccab43f41301fe24` |
| Ordered eager local import edges | `d10908301e22dc66696d0d9e77c03f44694fde1753125795aa25ba63adb093ef` |
| Public function and method documentation inventory | `08c4f1b5a176758002969ff9acf19913e99d46a21811a7c0dd2e020103e0ebb9` |
| [Earlier hosted coverage archive](https://github.com/strmt7/simple_ai_trading/actions/runs/47492375494/artifacts/15922251534) | `e541d29b13b461a056a7cec77f8dfd1a53a90e65fe86ec21ef8474838c3fe3ec` |

## CPU and native verification after archive planning separation

Source Python 3.13 at
`0e375ba38eef94ecec0e93a70105e5bfdbb86634`
completed 13,123 cases across 1,013 paths and eight groups:
13,035 passed, 80 skipped, eight failed and zero reported errors.
The eight failure identities matched the prior checkpoint exactly.
The hosted Windows and locked wheel jobs passed. The earlier unused import was removed and its hosted
Ruff job passed.
[Native job](https://github.com/strmt7/simple_ai_trading/actions/runs/47496406633/job/145600405175)
· [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47496406633/job/145600404977)
· [Ruff run](https://github.com/strmt7/simple_ai_trading/actions/runs/47496406627)

Locked Python 3.11.18 compiled 2,225 tracked Python files with
1,097,173 lines. The eager import inventory found 621 application
modules and 2,462 edges with zero unresolved targets or cycles.
The public contract inventory counted 5,025 functions and methods
across 614 modules, with 3,091 missing docstrings, 2,770 without
argument sections and 4,033 without annotated return or yield
sections.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `71130861a695ef6b0627bea5662239232e9787987988327eb9a0f5a172e11261` |
| Exact eight failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `6059893097b68e89c57b0c24b44505b1a131a51646e35ec1232a7d3e3f220453` |
| Ordered Python source manifest | `9f3dfe2b59a1e0529649fe85870770c986b929c508b8b1487aacbf20d29f579a` |
| Ordered eager local import edges | `c45cd2a8de836a8c5cdfe9ee7bb03d85e1d3b8d899acf67169d3f1f82f64b7cb` |
| Public function and method documentation inventory | `258bb43775f467f58db483af9b145e573f599fff371aed6938a883839a9a8821` |

## Hosted CPU verification after capture catalog correction

Hosted Python 3.12 at `c2dfd65c` passed 13,017 tests with 99
skips, eight failures and zero errors. The failed-case digest
`5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7`
matches the original-input baseline. All 111 measured changed
executable application lines had coverage. The coverage archive
contains the original hosted report.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47494425547/job/145594211905)
· [Coverage archive](https://github.com/strmt7/simple_ai_trading/actions/runs/47494425547/artifacts/15923347583)
(`3e41a8f186db918194314aff9367abe34dc9b5456786536c43b2e2871cd678ae`)

The hosted Linux job at `a00bd5e8` was superseded, while both
native Windows and locked wheel jobs passed. Its full preceding
local CPU checkpoint at `0e375ba3` is retained above.
[Native job](https://github.com/strmt7/simple_ai_trading/actions/runs/47498295912/job/145606306554)
· [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47498295912/job/145606306727)

## CPU verification after local readiness and capture lifecycle

Source Python 3.13 at
`7d558379eeb6f094ef7068d08d8996b757c84af0`
completed 13,233 cases across 1,013 paths and nine groups:
13,143 passed, 80 skipped, ten failed and zero errors.
Eight failures matched the exact original-input set. The other
two cases were the same stale capture conversion adapters that
the hosted locked wheel detected. Both pass in the corrected
735-case candidate scope, including the actual installed wheel.
[Fixture correction](../runtime-architecture/review.md#rebind-the-existing-capture-conversion-fixture-to-the-operator-boundary)

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `c35ce14ceeb098d2d1ffa02b290339de4489b3303fa9eec92103fb414ebb4ef7` |
| Original eight failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt with both new fixture identities | `f511cb25139de334713e9b0c734ee4b00f95d3acbc995441051e7729e32e8fbe` |

## Hosted archive planning checkpoint

Hosted Python 3.12 at `0e375ba3` passed 13,068 tests with
99 skips, eight failures and zero errors. The exact failure digest
matches the historical-input set. All 387 measured changed
executable application lines had coverage.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47496406633/job/145600405150)
· [Coverage archive](https://github.com/strmt7/simple_ai_trading/actions/runs/47496406633/artifacts/15924592077)
(`3df991d54b1a6d7cce8447cb1c2a51019d3a184927741abfbeea11362e989207`)

At `52860a1e`, both the hosted native Windows and locked Python
3.14 wheel jobs passed, including the corrected conversion
diagnostics. The local candidate also passed both fixtures.
[Native job](https://github.com/strmt7/simple_ai_trading/actions/runs/47500674658/job/145613767009)
· [Wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/47500674658/job/145613767410)

## CPU verification after doctor and saved model evidence qualification

Source Python 3.13 at
`52860a1e36cb4284c98067225b2271204cced254`
completed 13,287 cases across 1,014 test paths and nine groups.
There were 13,199 passes, 80 skips, exactly the eight original-input
failures and zero errors. Both stale conversion fixtures passed.
The selected path set differs from the `0e375ba3` checkpoint only
by the new readiness CLI test file; the path order and group
partition were recomputed. The failed-case identities match exactly.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `fcd265bb7b59a862b56473158b67d46337776540db9f0766dd1e99a702c3c8a4` |
| Exact eight failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `f3de0ce9b118be4d8f0502f025b150e335d109e2bf90346b6bd89c9ce5b6ba4a` |

## CPU verification after local report and market universe

Source Python 3.13 at
`5523acf4f47de8a64479a780370146f6e31d9899`
completed 13,335 cases across 1,017 test paths and nine groups:
13,247 passed, 80 skipped, exactly eight original-input failures
and zero errors. The path population adds only the three new report,
model compatibility and market universe test files. All eight failed
case identities matched the prior checkpoint exactly.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `28e36eb0c07fec8f5979f057d53f826045e76fc640cb1fc644a488855ad07a59` |
| Exact eight failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `fe1d67580ddcb2abd12c5242578b93d91161eec2121ce336304fe66f65081a25` |

Hosted Linux at `52860a1e` passed 13,232 tests with 99 skips,
the same eight original-input failures and zero errors. All 189
measured changed executable application lines had coverage.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47500674658/job/145613767166)
· [Coverage archive](https://github.com/strmt7/simple_ai_trading/actions/runs/47500674658/artifacts/15925668159)
(`76e109f0c9f5d312fae6beed772885342539e9835816671449deea3b1f0d44d9`)

## CPU verification after telemetry strategy and signal operators

Source Python 3.13 at
`998d37f51c7d6af8a22aba42a310c9c71b7812e7`
completed 13,644 cases across 1,020 test paths and nine groups:
13,556 passed, 80 skipped, exactly the eight original-input
failures and zero errors. The path population adds only the
source-grades, strategy and signal command test modules.
The eight failed-case identities are identical to the prior run.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `eb205f3ec336743a1c2eeee8500ff24474b7c1e4b6288723d5bf5b1368175da7` |
| Exact eight failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `7064b976b78ba7f6454814847ef302d76abb891362c87a8fdd14f06884f8a64c` |

Hosted Linux at `5523acf4` passed 13,280 cases with 99 skips,
exactly the eight original-input failures and zero errors. All
225 measured changed executable application lines had coverage.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47502677146/job/145619988999)
· [Coverage archive](https://github.com/strmt7/simple_ai_trading/actions/runs/47502677146/artifacts/15926294227)
(`ec43084f9b9c8e02c16fc8eb727a652c6d84c9febf90013afd3b189e1ad78a41`)

## CPU verification after strict JSON cache and bounded benchmark

Source Python 3.13 at
`79f5dafbb6272c02cafac3bd976034bb42e9dd8a`
completed 13,755 cases across 1,023 test paths and nine groups:
13,667 passed, 80 skipped, exactly eight original-input failures
and zero errors. The path population adds only the strict JSON,
external signal cache and signal benchmark test modules. All eight
failed-case identities match the preceding checkpoint.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `ba81293d99883b2f480b9c72704e33fae62a716d062513a5d5be36f6449b74fa` |
| Exact eight failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `98299559fb87083360a2a0803aa8cb311632f9c73513b9cde67c54c852ee334a` |

Hosted Linux at `998d37f5` passed 13,589 tests with 99 skips,
the same eight failed identities and zero errors. All 97 measured
changed executable application lines had coverage.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47505554977/job/145628899010)
· [Coverage archive](https://github.com/strmt7/simple_ai_trading/actions/runs/47505554977/artifacts/15927319970)
(`1573239fae9ab7d777ab544814bcf55b264769133946cf06264591489b66763b`)

## CPU verification after connection preparation risk and raw telemetry

Source Python 3.13 at
`17b8d2c680e4a37f7e413a5f2027fcefcb25f7fe`
completed 13,994 cases across 1,025 test paths and nine groups:
13,906 passed, 80 skipped, exactly eight original-input failures
and zero errors. The path set adds exactly the local connection and
preparation test modules to the preceding checkpoint. All eight
failed-case identities matched the prior checkpoint.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `4894d521287889dac0880d342ee191194ac1e6482bec9235f2ac71030b1c60b6` |
| Exact eight failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `e0b229f26977daf5bc8fc337c86272acdbe5e89376c60b142832cbae4d0a1b1b` |

## CPU verification after status terminal ranking and API budget

Source Python 3.13 at
`0a484738845ce6656feb9c6d2fe8e198f5e188bc`
completed 14,110 cases across 1,027 test paths and nine groups:
14,022 passed, 80 skipped, exactly eight original-input failures
and zero errors. The selected path set adds the operator-status
and API-budget contract test files. All eight failed-case identities
matched the preceding checkpoint.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `11152b96b73a3eb88696979b276a28d158c0044063f13c96c60311a963b9fe1e` |
| Exact eight failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `f2c1a586c291fc73758101b8e5a1c20035d9356e24139928dbb6473264333572` |

## CPU verification after execution liquidity and position exit

Source Python 3.13 at
`6b36bf1c253f73a733cdce21ac1b8f7723242c22`
completed 14,268 cases across 1,028 test paths and nine groups:
14,180 passed, 80 skipped, exactly eight original-input failures
and zero errors. The selected path set adds only the liquidity
session contract test file. All eight failed-case identities match
the preceding checkpoint.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `1e62e9dbc69b9b838a81677bc49a3ae1d57defd7613159c4bacefe26f799d29e` |
| Exact eight failed case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `d38bb176a9ac285a1f0f4a6d451a2b7ea26d5ed718f931715e49aabf80181b77` |

## CPU verification after feature interval asset and meta-label identity

Source Python 3.13 at
`bc04322ed457d7a4fd36aee2cbc6bc94d706ba1c`
completed 14,401 cases across 1,029 paths and nine groups.
14,312 passed, 80 skipped, and nine failed with zero errors.
The selected path set adds the standard feature signature contract
test file. The eight original-input failures matched the preceding
checkpoint exactly; the additional failure was
`tests/test_handoff_archive.py::test_current_entry_points_stay_compact_and_preserve_archive_routes`.
The combined agent entry points were 17,078 bytes, exceeding the
16 KiB contract.

The focused documentation repair reduces those entry points to
11,116 bytes, retaining the archive and resumption routes and
moving detailed navigation into the existing implementation guide
and source-bound review. All 16 handoff archive cases then passed.
The original full-suite JUnit is retained unmodified. Re-run the
complete CPU selection at the next exact commit before recording
another eight-failure-only local checkpoint.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit before documentation repair | `e88bd89a7afa59dd80409947a7d635da1e38ea2328fd0d138ac96e838593cc5f` |
| Focused repaired handoff verification | `115b4a721217f6c5eddec8a75c1f7d39268d20125254181e734f8bcdff58bac8` |
| Exact eight historical failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |

## CPU verification after routed capture and shadow clock qualification

Source Python 3.13 at
`9ea4514db6594a6dafc39057a450f38ffd459d03`
completed 14,690 cases across 1,029 paths and nine groups:
14,602 passed, 80 skipped, exactly eight original-input failures
and zero errors. The handoff-size regression at `bc04322e`
passed on this complete selection. Relative to the preceding
eight-failure checkpoint at `6b36bf1c`, the selected path set
adds only the standard feature signature contract test file.
All eight historical failed-case identities match exactly.

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `c59e99c7ee0ec0318b2b58d30377f45393616df0915cab9f3f88d4f4608a6a97` |
| Exact eight historical failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `d8f45b51cf9a44e98ef61b463598d14c2d52ac1f88597d7d0a792340dd788935` |

## CPU verification after exact dataset and cache admission

Source Python 3.13 at
`ca0b1946778e25bb9ed950510a4e85e636483f06`
completed 14,942 cases across 1,030 paths and ten groups:
14,854 passed, 80 skipped, exactly eight original-input failures
and zero errors. The selected path set adds only the maintained
microstructure public function contract test. All eight historical
failed-case identities match the preceding checkpoint exactly.

The hosted Linux job on the preceding exact commit `9ea4514d`
reported 14,635 passed, 99 skipped, the same eight failures and zero
errors; all 20 changed executable lines had coverage. Both the native
Windows and installed Python 3.14 wheel jobs passed for that commit.
[Hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47520455842/job/145675429267)
· [Coverage](https://github.com/strmt7/simple_ai_trading/actions/runs/47520455842/artifacts/15934372896)

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `6dd5f307c0fd6d15cc8a2b3236c5c0bd76eda06e872c0bfa3237ddd99b6fb503` |
| Exact eight historical failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `fc4f74b99b046ae2f84f367d8588bef0846362a0eec596bf5de204c921d1e836` |

## CPU verification after warehouse and model snapshot contracts

Source Python 3.13 at
`5cf2a2a07384864d5a772af41654343bdd67d268`
completed 15,112 cases across the same 1,030 selected paths and ten
groups: 15,024 passed, 80 skipped, exactly eight original-input
failures and zero errors. All eight historical failed-case identities
match the preceding checkpoint exactly.

The hosted Linux job on the preceding exact commit `ca0b1946`
reported 14,887 passed, 99 skipped, the same eight failures and zero
errors; all ten changed executable lines had coverage. Both native
Windows and installed Python 3.14 wheel jobs passed for that commit.
[Hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47523086436/job/145683508544)
· [Coverage](https://github.com/strmt7/simple_ai_trading/actions/runs/47523086436/artifacts/15935637174)

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `e4255dd613889ad8a2a2ade9e7c5652d67a7dd61e1b81753dbaf80805bed3a75` |
| Exact eight historical failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `ee87b8127d6db525b082ad63f0a6043caec5236d74a35c19a13467e56c7e4a79` |

## CPU verification after adaptive barrier and causal architecture contracts

Source Python 3.13 at
`32192f67441aca6dbc26258761433f0c7e6db606`
completed 15,352 cases across the same 1,030 selected paths and ten
groups: 15,264 passed, 80 skipped, exactly eight original-input
failures and zero errors. All eight historical failed-case identities
match the preceding checkpoint exactly.

The hosted Linux job on the preceding exact commit `5cf2a2a0`
reported 15,057 passed, 99 skipped, the same eight failures and zero
errors. The final documentation-only diff had no executable lines
with coverage information. Both native Windows and installed Python
3.14 wheel jobs passed for that commit.
[Hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47526132364/job/145692975875)
· [Coverage](https://github.com/strmt7/simple_ai_trading/actions/runs/47526132364/artifacts/15936529389)

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `5da17fdf2bdb66715df6b2ceaf6b559941e739a57762208edf1d2042eb3ac84b` |
| Exact eight historical failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `7c4bfafb9b2062e01cd80150991f7a50c96c4a4a0bf1b3ffcd4eae3018e3c20b` |

## CPU verification after native fold and recency weight contracts

Source Python 3.13 at
`913f0e5def653bb22ab51fa199e34cea607ac589`
completed 15,669 cases across the same 1,030 selected paths and ten
groups: 15,581 passed, 80 skipped, exactly eight original-input
failures and zero errors. All eight historical failed-case identities
match the preceding checkpoint exactly.

The hosted Linux job on the preceding exact commit `32192f67`
reported 15,297 passed, 99 skipped, the same eight failures and zero
errors, with coverage of all 33 changed executable lines. Both native
Windows and installed Python 3.14 wheel smoke passed on that commit
and on `913f0e5d`. The newer hosted Linux job was still in progress
when this verification was recorded.
[Hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47529309344/job/145702717706)
· [Coverage](https://github.com/strmt7/simple_ai_trading/actions/runs/47529309344/artifacts/15937513136)

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `85401777244c9df88afd912cbf7c72907b93e92755279a277723c2b65963d354` |
| Exact eight historical failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `d8341eaa9c174f2ef771ea6188102c404e198db202dd24bd69234ed7ec81b79c` |

## CPU verification after exact prequential and signal decay admission

Source Python 3.13 at
`0d01ea1a2f63d87b15f4f27fd613196f90bc8322`
completed 15,808 cases across the same 1,030 selected paths and ten
groups: 15,720 passed, 80 skipped, exactly eight original-input
failures and zero errors. All eight historical failed-case identities
match the preceding checkpoint exactly.

The hosted Linux job on the preceding exact commit `913f0e5d`
reported 15,614 passed, 99 skipped, the same eight failures and zero
errors, with coverage of all 19 changed executable lines. Both
native Windows and installed base Python 3.14 wheel jobs passed on
that commit and on `0d01ea1a`. The newer hosted Linux job was
still in progress when this verification was recorded.
[Hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47532815855/job/145713564278)
· [Coverage](https://github.com/strmt7/simple_ai_trading/actions/runs/47532815855/artifacts/15939876130)

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `7316adc1f095e3522725ea5cea30adb9c8e58b5a30ffc19234b8a8588f672b7e` |
| Exact eight historical failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `8e087bb7292b6d489e8b096dbf4ba18e84da86d86f3fa444b041ed7c4f7746c6` |

## CPU verification after shared model public contracts

Source Python 3.13 at
`b9ba465ab4f69d6e7d4efe23f34aeb200a66a08c`
completed 15,913 cases across the same 1,030 selected paths and ten
groups: 15,825 passed, 80 skipped, exactly eight original-input
failures and zero errors. The exact eight historical failed-case
identities match the preceding checkpoint.

The hosted Linux job on that exact revision reported 15,858 passed,
99 skipped, the same eight failures and zero errors. The status-only
diff had no separately executable lines. Native Windows and locked
base Python 3.14 wheel smoke passed. Ruff, Vulture, Super Linter
and CodeQL passed. The subsequent source refactors are individually
qualified; their next full CPU run includes the new shared-action
contract test module.

[Hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47539428513/job/145734124153)
· [Coverage](https://github.com/strmt7/simple_ai_trading/actions/runs/47539428513/artifacts/15941996433)

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `0edce22bf1959b29cb040b3cbf38be71d2cf28ce27eb88d4fb42db51559f4835` |
| Exact eight historical failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `e1eac59d880019bb2f5f0676cd6e9d7dfe061a52ed8fb4514caf66e5f9dcfa6d` |

## CPU verification after shared action and signal path admission

Source Python 3.13 at
`ea928efe6781cce88d82317e7bfacd65d2cec757`
completed 15,990 cases across 1,031 selected paths and ten groups:
15,902 passed, 80 skipped, exactly eight original-input failures and
zero errors. The additional path is the shared-action contract test
module. All eight historical failed-case identities remain identical.

Native Windows and the locked base Python 3.14 wheel job passed on
that exact revision. Ruff, Vulture, Super Linter and CodeQL passed.
The newer hosted Linux job was still running when the local
verification was recorded. No historical input was substituted.

[Hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47543067698/job/145745462745)
· [Native Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47543067698/job/145745462561)
· [Locked wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47543067698/job/145745462777)

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `518b3ac4b8cf300f458e7e1fff757164a831197dff8965db6ddb92500c2fa6ab` |
| Exact eight historical failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `1f2702321e1abe019589c7ca13354a92864bb14e6aa2eb26f052ce6947a926a7` |

## CPU verification after shared calibration and temporal replay admission

Source Python 3.13 at
`392f90ffb87be81861ecfb465cdc501e131691c5`
completed 16,155 cases across 1,031 selected paths and ten groups:
16,067 passed, 80 skipped, exactly eight original-input failures and
zero errors. The nine synthetic diagnostics that failed on the intermediate
checkpoint now pass. All eight historical failed-case identities remain identical.

Native Windows and the locked base Python 3.14 wheel job passed on
that exact revision. Ruff, Vulture, Super Linter and CodeQL passed.
The newer hosted Linux job was still running when the local
verification was recorded. No historical input was substituted.

[Hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47550295371/job/145768195190)
· [Native Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47550295371/job/145768194984)
· [Locked wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47550295371/job/145768195323)

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `4f027773ba31694a379a2faa7abdfc0bdc5fcd47dfc1fdf54e6a8a53b1491c3a` |
| Exact eight historical failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `1793adeba36b9696026876d6f9ecc6afe19374a58657c27dd948cc35fd989e8d` |

## CPU verification after temporal scaler and barrier source admission

Source Python 3.13 at
`b98b5dd24826096c1c080dd0f701ad8efab066ab`
completed 16,177 cases across 1,031 selected paths and ten groups:
16,089 passed, 80 skipped, exactly eight original-input failures and
zero errors. All eight historical failed-case identities remain identical.

Native Windows and the locked base Python 3.14 wheel job passed on
that exact revision. Ruff, Vulture, Super Linter and CodeQL passed.
The newer hosted Linux job was still running when the local
verification was recorded. No historical input was substituted.

[Hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47553221525/job/145777403830)
· [Native Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47553221525/job/145777404063)
· [Locked wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47553221525/job/145777404360)

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `1881b45789102a56026cb0e1f4917b80287df7f95504568f1fba5bd07c5bd134` |
| Exact eight historical failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `803438a0aaa2f1d1619ad2770b48d8f359cd979278a0fd3126c1a797ca3082b9` |

## CPU verification after canonical source and funding-bound admission

Source Python 3.13 at
`b6fbcebc22085cdb227302bda1a38d826bfa4c62`
completed 16,223 cases across 1,032 selected paths and ten groups:
16,133 passed, 80 skipped, ten failed and zero errors. The eight
original failed-case identities are retained; two additional
architecture assertions expect the old import boundaries.

- `test_polymarket_authority_modules_keep_venue_boundaries_independent`
- `test_live_polymarket_local_import_graph_is_explicitly_isolated`

Keep both guards and amend only the explicit neutral JSON helper
dependency. Its imports must remain independent of venue, account
and model state. Repeat the complete CPU checkpoint after correction.
The new array contract test path is included; no historical input
was substituted.

The previous `b98b5dd2` hosted Linux job passed 16,122 cases, skipped
99 and failed exactly the original eight, with no errors and 100%
coverage of 62 changed executable lines. The `b6fbcebc` locked wheel
and static jobs passed; Windows failed the first architecture guard.

[Previous hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47553221525/job/145777403830)
· [Current native Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47556368803/job/145787410718)
· [Current locked wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47556368803/job/145787410990)

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `1e44bbb463064329c7d3c7021ea1f175196c8a6e64364e9fa292521e9226ca7b` |
| Original eight historical failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled regression receipt | `1bcf8c0ddff1897bd98bb54123e78779d5ccd9411568b13f3fcaea1bfef7c830` |

## CPU verification after exact funding and stateful source admission

Source Python 3.13 at
`41ec067a5a4d4aee5d7ffad4c76455261b0fb9bd`
completed 16,240 cases across 1,032 selected paths and ten groups:
16,151 passed, 80 skipped, nine failed and zero errors. All eight
original failed-case identities are retained. Both additional
venue-isolation failures from the preceding checkpoint passed.
One documentation provenance assertion failed:
`test_tracked_repo_does_not_publish_synthetic_financial_evidence`.
Four software timing descriptions used reserved wording; correct
the wording without weakening the audit or claiming financial evidence.
No historical input was substituted.

Hosted Linux at `b6fbcebc` passed 16,166 tests, skipped 99, failed
the original eight and both since-corrected architecture assertions,
and reported zero errors and 100% changed-line coverage (16 lines).
The corrected `41ec067a` native Windows, locked wheel and static jobs
passed. The corrected hosted Linux job was still running.

[Previous hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47556368803/job/145787410962)
· [Corrected native Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47559423435/job/145796992726)
· [Corrected locked wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47559423435/job/145796993037)

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `9c1b6382c43ebfdfda57e5e7fea3f660e5caa690c6c3600bb550fb7c7ac00a99` |
| Original eight historical failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled regression receipt | `42e8a1708dc11681472592f3052e844cf97cb97dce5eac16a9c4454c3d1064fa` |

## CPU verification after distributional and utility admission

Source Python 3.13 at
`5376c468c425af000537f4bfb10eedb9061e82bb`
completed 16,273 cases across 1,032 selected paths and ten groups:
16,185 passed, 80 skipped, exactly eight original-input failures
and zero errors. Every historical failure identity is unchanged.
The earlier provenance wording and both venue-isolation assertions
passed. No historical input was substituted.

The preceding `41ec067a` hosted Linux job passed 16,183 cases with
99 skips, ten failures and zero errors. Eight were the original-source
failures, one the since-corrected provenance wording assertion and one
a historical DirectML publication assertion comparing a retained
receipt against mutable current source. The latter path was outside
the selected local CPU suite. Bind that evidence to the original
revision and include the static receipt path in the next local suite.
The exact `5376c468` hosted Windows, locked wheel and static jobs passed;
hosted Linux was still running.

[Previous hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47559423435/job/145796992965)
· [Current native Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47562607187/job/145807112117)
· [Current locked wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47562607187/job/145807111888)

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `a16c3147cc863e85809b109e57109d28a31a8e7995f67a6904d4c2f592c48ba1` |
| Original eight historical failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `d127457b90aa0d148f6be008e4ab6bfee3e95a73af6345b6770f6e4e6d094b76` |

## CPU verification after historical source receipt correction

Source Python 3.13 on
`d9c0cd725835599b480c3fe0d40833580c37572e`
completed 16,293 cases over 1,033 selected paths and ten groups:
16,205 passed, 80 skipped, eight original-input failures and zero
errors. The original eight failed-case identities are unchanged.
The historical DirectML source receipt now passes without any GPU
execution. No historical economic input was substituted.

The preceding `5376c468` hosted Linux job passed 16,217 cases
with 99 skips, nine failures and zero errors. Eight were the original
source failures and one the since-corrected historical DirectML source
receipt assertion. The current hosted native Windows, locked wheel and
static jobs passed; Linux was still running when recorded.

[Previous hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47562607187/job/145807112182)
· [Current hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47565932568/job/145817550203)
· [Current native Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47565932568/job/145817550371)
· [Current locked wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47565932568/job/145817550335)

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `2a469889458258317e38ad31ce76fd0ca2c660d0d27a2251c4bc7538339ba3b9` |
| Original eight historical failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `490371a4bc63d406c293b486980cb5fc95333601b8010c51e4473bb63fd83503` |

## CPU verification after Round74 and paired action admission

Source Python 3.13 on
`6fa5553db23426d6fdc8a612b33ef71a3e9fd8fd`
completed 16,441 cases over 1,033 selected paths and ten groups:
16,352 passed, 80 skipped, eight original-input failures, one
historical preregistration source assertion and zero errors. All
eight original failed-case identities are unchanged. The first
attempt additionally reported two scratch-volume SQLite write
failures and one mocked durable pause decision timeout. Rerun the
affected groups on the same exact source and retain the initial
report; neither failure recurred on the isolated group retries.
The historical DirectML source receipt remains a static CPU check;
no hardware or historical economic input was substituted.

The preceding `d9c0cd72` hosted Linux job passed 16,236 cases with
99 skips, exactly eight original-input failures and zero errors.
Its one changed executable line had full coverage. The intermediate
`ccb4fa2f` Linux job was superseded, with native Windows and locked
wheel success. Current `6fa5553d` static, native Windows and locked
wheel jobs passed; hosted Linux was still running when recorded.

[Previous hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47565932568/job/145817550203)
· [Current hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47571061949/job/145833743659)
· [Current native Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47571061949/job/145833743465)
· [Current locked wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47571061949/job/145833743712)

| Verification artifact | SHA-256 |
| --- | --- |
| Combined JUnit | `dca9e918c39d9f917053afd351a249563740dd4d74b294e39ba98ba31cf4f3a7` |
| Original eight historical failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reviewed checkpoint failed-case identities | `272330dfbaec88670e2ac68dbb01a4d8c17b41ba134aefb83aad8068b7222126` |
| First-attempt combined JUnit | `3d2bd619baf466b9432dad278c734a76bcf38c1c260b8692f358388433f6d78d` |
| Reconciled outcome receipt | `e4125c9ba007e2fcf00bb78645a7fb08dd0aea074b70f902358282ce46809927` |

## CPU verification after tape depth and shared numeric admission

Source Python 3.13 on
`52083541b59319b93361da9f7deae75088bc174f`
completed 16,527 cases over 1,033 selected paths and ten groups:
16,438 passed, 80 skipped, eight unchanged original-input failures,
one authored financial-terminology assertion and zero errors. The prior
Round 76 historical source assertion now passes with the immutable
source receipt verified at its registered commit. The mocked pause
fixture also passes in the complete group. No economic input was
substituted, and no accelerator or real venue was qualified.

The completed `6fa5553d` hosted Linux job recorded 16,383 passed, 99
skipped, nine failures with the same identity digest as its reconciled
local run, no errors and all 41 changed executable lines covered.
Its native Windows, locked wheel and static checks passed.
The `52083541` hosted Linux job stopped at its preliminary
financial-terminology audit, before Python suite execution. Native
Windows, locked wheel, Ruff, Vulture, Super Linter and CodeQL passed.
The corrected documentation is qualified separately in the following
publication rather than relabelling the earlier exact test result.

[Earlier hosted full Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47571061949/job/145833743659)
· [Current hosted Linux precheck](https://github.com/strmt7/simple_ai_trading/actions/runs/47576322193/job/145850339922)
· [Current native Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47576322193/job/145850340132)
· [Current locked wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47576322193/job/145850340135)

| Verification artifact | SHA-256 |
| --- | --- |
| Exact source combined JUnit | `d9abcf2bfab6aac6b2f0f48609a32c005de11cd5262b946240db34c1aa5543e4` |
| Original eight failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Current nine failed-case identities | `fae6ab61f246dd4c6e4715cd047f732b3c8af65e9608bddf38250c6aaf6ff368` |
| Reconciled outcome receipt | `5d9eccc591378ec134ee9c08833640870c240ea3b8f20f3d9a44006693156f4f` |

## CPU verification after tape report and price discovery evaluation contracts

Source Python 3.13 on
`9872da00a8e6601e7e7941424e5cfff54d2370d1`
completed 16,635 cases over 1,034 selected paths and ten groups:
16,546 passed, 80 skipped, eight unchanged original-input failures,
one static neutral-dependency allowlist assertion and zero errors.
The previous authored financial-terminology regression no longer fails.
The additional test path verifies canonical JSON evidence in ten optional
CPU model modules. The remaining static assertion concerns precisely the
new standard-library regular-expression import in the neutral JSON
contract. The publication corrects that narrow allowlist separately;
no venue boundary or economic acceptance rule changes.

The completed `7609829a` hosted Linux job recorded 16,470 passed,
99 skipped, exactly the eight original-input failed-case identities,
zero errors and no changed executable coverage lines. Native Windows
and locked wheel passed. The intermediate `daf5fe73` Linux job was
superseded; its Windows and wheel jobs passed. Ruff, Vulture, Super
Linter and CodeQL completed successfully for `9872da00`; its full CI
result was not yet available when recorded.

[Verified full Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47578547431/job/145857447599)
· [Verified native Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47578547431/job/145857447245)
· [Verified locked wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47578547431/job/145857447441)
· [Current CI](https://github.com/strmt7/simple_ai_trading/actions/runs/47581647306)

| Verification artifact | SHA-256 |
| --- | --- |
| Exact source combined JUnit | `c113a58ca9a20c94abfc8d13c1c2f4b486d51509913d289bf76fcf93b2d0e0d4` |
| Original eight failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Current nine failed-case identities | `37bfa21040820ad36bf8ce1027a9fe2c4421ccfbe939fcf10cc78792b9e748fc` |
| Reconciled outcome receipt | `5b4b2fe718aede76cb0731186ff0d830e81476c8216919a835c0e1cb69be4283` |

## CPU verification after tape calendar and prediction persistence contracts

The exact source checkpoint `d96db4d66511d53ba407e5781ba0908271489e10` completed 16,737
cases over the same 1,034 paths and 11 independently recorded groups:
16,649 passed, 80 skipped, eight failed and zero errors. The prior
neutral-module standard-library allowlist failure is resolved. All eight
remaining failures match the original historical input identities exactly.
The scratch execution restarted during group ten; the first nine groups
were verified against their original source tree and JUnit digests, then
the interrupted group was repeated. No case from an incomplete attempt
was counted. Completed fixtures were archived and compared before local
removal. The seven previously excluded hardware or specialist dependency
paths remain outside this selected CPU scope.

The `9872da00` hosted Linux job completed 16,577 passed, 99 skipped,
nine failed and zero errors, with the same eight original inputs and
the neutral standard-library allowlist assertion. Its 20 changed
application lines had coverage. Windows failed on that same static
assertion; the locked wheel smoke passed. The subsequent `d447a5f8`
and `d96db4d6` native Windows and locked wheel jobs passed. Ruff,
Vulture, Super Linter and CodeQL also passed on `d96db4d6`.
The latest hosted Linux job was not complete when this evidence was
observed. No release, native workstation or market authority follows
from this software-only checkpoint.

[Prior hosted Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47581647306/job/145867212854)
· [Current Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47586095383/job/145881344873)
· [Current wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47586095383/job/145881345085)
· [Current CI](https://github.com/strmt7/simple_ai_trading/actions/runs/47586095383)

| Verification artifact | SHA-256 |
| --- | --- |
| Exact source combined JUnit | `36a0027834a962d224c938aeee38fd0a620b655db1797224795c9240e9579164` |
| Original and current failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `a0790d43b62439f3481ede2faca2270cdbc5f89f58bec36ca9eae8902444ed61` |

## CPU verification after native experiment and screening study contracts

The exact source checkpoint `a90e25f808a40e92d8ab2c9a2d53820edf518672` completed 16,910
cases over the same 1,034 paths and 11 verified groups:
16,822 passed, 80 skipped, eight failed and zero errors. The remaining
failure identities are exactly the same original historical-input
cases. The execution restarted after group six; the first six receipts
were verified against the same source tree and the incomplete invocation
was not counted. This selection still excludes the seven designated
hardware or specialist dependency paths.

The hosted Linux job for `d447a5f8` recorded 16,672 passed,
99 skipped, exactly eight original-input failures and zero errors;
all 44 changed executable lines had coverage. The exact `d96db4d6`
hosted Linux job recorded 16,680 passed, 99 skipped, those same eight
failed-case identities and zero errors; all 43 changed executable
lines had coverage. Windows and the locked wheel passed at both
checkpoints. For `a90e25f8`, Windows, locked wheel, Ruff, Vulture,
Super Linter and CodeQL passed; its hosted Linux job was still in progress
when observed. These are software-only receipts, not workstation or
economic qualification.

[Previous Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47585630913/job/145879849322)
· [Verified full Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47586095383/job/145881345258)
· [Current Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47590716230/job/145896211288)
· [Current wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47590716230/job/145896211450)
· [Current CI](https://github.com/strmt7/simple_ai_trading/actions/runs/47590716230)

| Verification artifact | SHA-256 |
| --- | --- |
| Exact source combined JUnit | `6581ab6499dd5218e6525fc1100deff3e4cf67e67ffff23849208a4268632c13` |
| Original and current failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `2c8b610914911ebd641402e78d8dd284da51d2c5e62efb88042d7e2dd65ef228` |

## CPU verification after native price discovery data and model contracts

The exact source checkpoint `dec74334712967f30a46cd6d50031530347d8d6c` completed 17,037
cases over the same 1,034 paths and 11 verified groups:
16,949 passed, 80 skipped, eight failed and zero errors. The remaining
failure identities are exactly the same original historical-input
cases. All group receipts were verified against the same source tree. This
selection still excludes the seven designated
hardware or specialist dependency paths.

The exact hosted Linux job for `a90e25f8` recorded 16,853 passed,
99 skipped, exactly eight original-input failures and zero errors;
all 35 changed executable lines had coverage. For `dec74334`, Windows,
locked wheel, Ruff, Vulture, Super Linter and CodeQL passed; hosted Linux
was still running when observed. These are software-only receipts, not
workstation or economic qualification.

[Verified Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47590716230/job/145896211505)
· [Current Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47594394622/job/145907879390)
· [Current wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47594394622/job/145907879268)
· [Current CI](https://github.com/strmt7/simple_ai_trading/actions/runs/47594394622)

| Verification artifact | SHA-256 |
| --- | --- |
| Exact source combined JUnit | `1761594a35321c7ad34099afeca36fa1f92f94f62c087a319042e50d52a3eaad` |
| Original and current failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `669c7a9c49eb3e7c0c9ccabef52bc09990ee6d34401e0b385e6100d891b1f3e8` |

## CPU verification after price discovery statistical and depth screen contracts

The exact source checkpoint `f8db1e3bc15d897873c5bbc768408c76205e3b3d` completed 17,158
cases over the same 1,034 paths and 11 verified groups:
17,070 passed, 80 skipped, eight failed and zero errors. The remaining
failure identities are exactly the same original historical-input
cases. All group receipts were verified against the same source tree. This
selection still excludes the seven designated
hardware or specialist dependency paths.

The exact hosted Linux job for `dec74334` recorded 16,980 passed,
99 skipped, exactly eight original-input failures and zero errors;
all 46 changed executable lines had coverage. For `f8db1e3b`, Windows,
locked wheel, Ruff, Vulture, Super Linter and CodeQL passed; hosted Linux
was still running when observed. These are software-only receipts, not
workstation or economic qualification.

[Verified Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47594394622/job/145907879471)
· [Current Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47598164693/job/145919974368)
· [Current wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47598164693/job/145919974351)
· [Current CI](https://github.com/strmt7/simple_ai_trading/actions/runs/47598164693)

| Verification artifact | SHA-256 |
| --- | --- |
| Exact source combined JUnit | `42d7ba35a5639903dcb51d9351d6c0e1f5dbd53d34fca0ace0b69dfacb8e596b` |
| Original and current failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `83157c5951964aa98587d389beabdad811b1998b0960a049d82e91e5450e5f4e` |

## CPU verification after complete causal depth stress model contracts

The exact source checkpoint `fac77bfe5969554c1e5423f187c4b455e1d13795` completed 17,235
cases over the same 1,034 paths and 11 verified groups:
17,147 passed, 80 skipped, eight failed and zero errors. The remaining
failure identities are exactly the same original historical-input
cases. All group receipts were verified against the same source tree. This
selection still excludes the seven designated
hardware or specialist dependency paths.

The exact hosted Linux job for `f8db1e3b` recorded 17,101 passed,
99 skipped, exactly eight original-input failures and zero errors;
all six changed executable lines had coverage. For `fac77bfe`, Windows,
locked wheel, Ruff, Vulture, Super Linter and CodeQL passed; hosted Linux
was pending when observed. These are software-only receipts, not
workstation or economic qualification.

[Verified Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47598164693/job/145919974069)
· [Current Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47602343172/job/145933178225)
· [Current wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47602343172/job/145933178387)
· [Current CI](https://github.com/strmt7/simple_ai_trading/actions/runs/47602343172)

| Verification artifact | SHA-256 |
| --- | --- |
| Exact source combined JUnit | `96a97b43aed8a28557051cfb60f82a09e2b1def1508db7475326c60561964251` |
| Original and current failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `7ffd134126daa3b20a9d4fa1fd6e634c91df36176d83ba128698ecdd548c17c0` |

## CPU verification after bounded price evaluation and standalone runner contracts

The exact source checkpoint `5f78eae18e8924451fbf0b557f54aa059bdbc138` completed 17,327
cases over the same 1,034 paths and 11 verified groups:
17,239 passed, 80 skipped, eight failed and zero errors. The remaining
failure identities are exactly the same original historical-input
cases. All group receipts were verified against the same source tree. This
selection still excludes the seven designated
hardware or specialist dependency paths.

The exact hosted Linux job for `f8db1e3b` recorded 17,101 passed,
99 skipped, exactly eight original-input failures and zero errors;
all six changed executable lines had coverage. `fac77bfe` completed
Windows and locked wheel smoke, while its queued Linux job was cancelled.
For `5f78eae1`, Windows, locked wheel, Ruff, Vulture, Super Linter and
CodeQL passed; hosted Linux was still running when observed. These are
software-only receipts, not workstation or economic qualification.

[Verified Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47598164693/job/145919974069)
· [Cancelled Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47602343172/job/145933178393)
· [Current Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47606378088/job/145945798818)
· [Current wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47606378088/job/145945799052)
· [Current CI](https://github.com/strmt7/simple_ai_trading/actions/runs/47606378088)

| Verification artifact | SHA-256 |
| --- | --- |
| Exact source combined JUnit | `3239d2b352ddac758ce17ed397a05766b9fe9513ecfa04ce5b8f79c6b56131bb` |
| Original and current failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `4da7a4c53832f67a8f14fd573dc2aae5234092a01ba4d3269f584f00f22201fa` |

## CPU verification after frozen corpus and shared ingestion contracts

The exact source checkpoint `27f8836a0e1dbd96707c5024c2973fe980b198cc` completed 17,430
cases over the same 1,034 paths and 11 verified groups:
17,342 passed, 80 skipped, eight failed and zero errors. The remaining
failure identities are exactly the same original historical-input
cases. All group receipts were verified against the same source tree. This
selection still excludes the seven designated
hardware or specialist dependency paths.

The exact hosted Linux job for `5f78eae1` recorded 17,270 passed,
99 skipped, the same eight original-input failures and zero errors.
The hosted changed-range report had no application coverage lines for
the standalone tool-only change; the local tool-inclusive receipt
verified all seven changed executable lines. For `27f8836a`, Windows,
locked wheel, Ruff, Vulture, Super Linter and CodeQL passed; hosted
Linux was still running when observed. These are software-only receipts,
not workstation or economic qualification.

[Verified Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47606378088/job/145945799056)
· [Current Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47610942234/job/145960252705)
· [Current wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47610942234/job/145960252644)
· [Current CI](https://github.com/strmt7/simple_ai_trading/actions/runs/47610942234)

| Verification artifact | SHA-256 |
| --- | --- |
| Exact source combined JUnit | `c81af11a01b398cfbf526e1119f5152a301ea5f22d9358b7ae968617697e14e6` |
| Original and current failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `d5752fc595cb1ee7745ac8d2ec50548c671e54a30d52a39852c3a3c8fd000ed2` |

## CPU verification after retained flow integrity and causal aggregation

The exact source checkpoint `c9344c118060fb536cc784cb799acf23d2e5bbc8` completed 17,487
cases over the same 1,034 paths and 11 verified groups:
17,399 passed, 80 skipped, eight failed and zero errors. The remaining
failure identities are exactly the same original historical-input
cases. All group receipts were verified against the same source tree. This
selection still excludes the seven designated
hardware or specialist dependency paths.

The exact hosted Linux job for `27f8836a` recorded 17,373 passed,
99 skipped, exactly eight original-input failures and zero errors.
The documentation-only application diff had no changed coverage
lines. For `c9344c11`, Windows, locked wheel, Ruff, Vulture, Super
Linter and CodeQL passed; hosted Linux was running when observed.
These are software-only receipts, not physical workstation or
economic qualification.

[Verified Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47610942234/job/145960252438)
· [Current Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47615118483/job/145973376565)
· [Current wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47615118483/job/145973376580)
· [Current CI](https://github.com/strmt7/simple_ai_trading/actions/runs/47615118483)

| Verification artifact | SHA-256 |
| --- | --- |
| Exact source combined JUnit | `3f45f701ada5651f7e554a603731a177bd8b5ecc640f4ab4c6121174309d68e5` |
| Original and current failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `61a0bb16b361d1666405326ba729c9d218e1e6f65d5364f12133c7df4c94239a` |

## CPU verification after BTC history inventory and certified ingestion

The exact source checkpoint `c9fd4b54134119c67aa0ebfd6b5ac6433c527566` completed 17,540
cases over the same 1,034 paths and 11 verified groups:
17,452 passed, 80 skipped, eight failed and zero errors. The remaining
failure identities are exactly the same original historical-input
cases. All group receipts were verified against the same source tree. This
selection still excludes the seven designated
hardware or specialist dependency paths.

The exact hosted Linux job for `c9344c11` recorded 17,430 passed,
99 skipped, exactly eight original-input failures and zero errors.
All 12 changed executable lines had coverage. For `c9fd4b54`,
Windows, locked wheel, Ruff, Vulture, Super Linter and CodeQL passed;
hosted Linux was pending when observed. These are software-only
receipts, not physical workstation or economic qualification.

[Verified Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47615118483/job/145973376340)
· [Current Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47619086100/job/145985841019)
· [Current wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47619086100/job/145985840691)
· [Current CI](https://github.com/strmt7/simple_ai_trading/actions/runs/47619086100)

| Verification artifact | SHA-256 |
| --- | --- |
| Exact source combined JUnit | `86390386b474fe2942a7730ce2f34f4be42371120a54e5fe84c0f32edff37b19` |
| Original and current failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `eef4d115dbe1489fe4ab267c38c3cfdb84fdae4d9930276f049b11ce41034c7a` |

## CPU verification after shared warehouse and archive boundaries

The exact source checkpoint `9aa7cbe85982cb9c25094a0bec1baebbc0fada42` completed 17,604
cases over the same 1,034 paths and 11 verified groups:
17,516 passed, 80 skipped, eight failed and zero errors. The remaining
failure identities are exactly the same original historical-input
cases. All group receipts were verified against the same source tree. This
selection still excludes the seven designated
hardware or specialist dependency paths.

The last completed exact hosted Linux job at observation, `c9344c11`,
recorded 17,430 passed, 99 skipped, exactly eight original-input failures
and zero errors; all 12 changed executable lines were covered. The
`c9fd4b54` and `77edfe2a` hosted Linux runs were cancelled after
superseding pushes. The exact current `9aa7cbe8` Windows, locked wheel,
Ruff, Vulture, Super Linter and CodeQL passed; hosted Linux was pending
when observed. These are software receipts, not physical workstation or
economic qualification.

[Verified Linux](https://github.com/strmt7/simple_ai_trading/actions/runs/47615118483/job/145973376340)
· [Current Windows](https://github.com/strmt7/simple_ai_trading/actions/runs/47624112169/job/146001565293)
· [Current wheel](https://github.com/strmt7/simple_ai_trading/actions/runs/47624112169/job/146001565443)
· [Current CI](https://github.com/strmt7/simple_ai_trading/actions/runs/47624112169)

| Verification artifact | SHA-256 |
| --- | --- |
| Exact source combined JUnit | `71f439bd2dfe911165874d0395d2e119bd841d790d6c88e1b53a700addfc420a` |
| Original and current failed-case identities | `5da23da31c0ddaa97c25b51d933386a031193acffdcd53e5d58091d0d8a0a2b7` |
| Reconciled outcome receipt | `b1eb6b1fbd6078dedecc57e2bb05b8e7275d1c8332c8aa2b1fbc70e795bda7ae` |
