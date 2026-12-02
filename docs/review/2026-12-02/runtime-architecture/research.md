# Primary-source research for runtime architecture

The December 2 documentation pass used the isolated Crawl4AI provider
`0.9.5+flitzzip.portable2` from FlitzZip revision
`faec51ccacfba6fbe65bcc037a8767de1cb39cf7` with the reviewed lock
`6a42b0ff5ff6c63c843c6329ce823b819fd4f6f068e68d1836ab6dbec96e8f2f`.
Each distinct page had one navigation, robots checking and a 45-second page
timeout. The provider's native results remain in ignored storage. The initial
Chromium installation ran out of disk space. Installation and diagnostics passed
after completed fixture directories were removed. [Provider setup](https://github.com/strmt7/FlitzZip/blob/faec51ccacfba6fbe65bcc037a8767de1cb39cf7/docs/crawl4ai.md)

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

Continue with the USD-M contract, Polymarket order and fill lifecycles,
Windows DPI and keyboard behavior, and
time-series evaluation methodology. Compare product capabilities using their
own published documentation before describing the repository's distinction.
[Architecture review](review.md) · [Binance documentation attempt](https://developers.binance.com/en/docs/binance-spot-api-docs/rest-api/market-data-endpoints)
