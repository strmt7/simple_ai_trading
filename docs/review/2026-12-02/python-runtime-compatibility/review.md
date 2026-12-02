# Locked CPU runtime compatibility

An isolated CPython 3.14.10 installation of the prior lock stopped at NumPy
2.2.6. The install required published wheels and the selected pin had no
compatible wheel. HftBacktest 2.4.4 still requires NumPy below 2.3. The base
runtime now selects NumPy 2.5.5 on Python 3.14 and keeps NumPy 2.2.6 on Python
3.11 through 3.13. The HftBacktest conversion dependencies apply on the
earlier range. The CLI gives Python 3.14 users the raw-capture option before
starting conversion or accessing the venue.
[HftBacktest package](https://pypi.org/project/hftbacktest/2.4.4/) · [NumPy 2.5.5 release artifacts](https://pypi.org/project/numpy/2.5.5/#files)

The lock comparison preserved the source artifact identities and hashes of
all 150 existing pins. NumPy 2.5.5 was the sole new version. An offline
Python 3.13 dry run selected the original NumPy and HftBacktest versions.
The updated lock SHA-256 was
`0fb0c6408c2dd6275982c8c494b78182ab70b189b2e13eff8fc0b2af044a055f`.

| Scope | Result |
| --- | --- |
| CPython 3.12.14 | The installed supervisor checkpoint passed 105 SDK and control tests. The replacement wheel installed with NumPy 2.2.6 and HftBacktest 2.4.4 and passed all 19 native normalization tests. |
| CPython 3.14.10 | The new lock installed from published wheels. The installed package passed 236 tests with 16 optional skips and zero failures or errors. The suite exercised CPU features, model and backtest behavior, the Polymarket SDK and supervised Stop. |
| CLI and ABI | Both installed interpreters reported SQLite 3.53.1 and the same generated command contract digest. The Python 3.14 wheel passed module help and both POSIX launcher help checks from a directory containing spaces and a percent sign. |
| Source verification | All 145 focused tests passed on Python 3.13. The branch covered all four changed executable CLI lines. Two PyTorch parity tests now skip when the optional dependency is absent and still run wherever it is installed. |

The final installed wheel was built from its source distribution and matched
all 596 Python modules byte-for-byte. The SHA-256 was
`141cb06e6bddae75adf2a34b1b1417c12a6f1eb703bbe4fcf0faf8db98f3f230`.
The portable candidate's base requirements export synced with mandatory
hashes on clean Python 3.13 and 3.14 profiles. Each installed the same wheel
and selected its intended NumPy version. The requirements SHA-256 was
`a8735b6126bee1b7ab50a74085361417f8a6803ec76253087d9e9726de988f8b`.
The Python 3.14 JUnit SHA-256 was
`bb4645fd259c1b0346fae093732b86cfa4e44b95cb8d9ac765b73776cac1ebf2`.
The Python 3.12 normalization JUnit SHA-256 was
`26f2ab29b276a1096ee3698300d6a932c4bea4e4824033ff274e4bf8727f2bd9`.
The 300-candle basic and 1,500-candle advanced fixtures returned the same
serialized feature packets on Python 3.12 and 3.14. The combined packet
SHA-256 was `1288e86975bf29943159628cf358f59200de7615f2d852855f94ad2730c28dd7`.
All fixtures used synthetic markets and private test state.

## Candidate source integrity

A direct wheel build reused the setuptools build directory and retained the
deleted `polymarket_http_process.py` module. The portable builder and Python
3.14 smoke now build the wheel from the source distribution. They compare
the wheel's Python module membership and bytes to the checkout before
installation or bundling. Both `uv build` and the Python release builder
produced matching source contents in the same working directory. The old
wheel was rejected. Three synthetic tests exercised surplus, missing and
changed modules. All 122 targeted source checks passed, including the
updated Polymarket test that fixes the exact local dependency graph. Its
JUnit SHA-256 was
`2d9ca6dec7a3976835034cceaba29c25198d7be201c5eeb4fe31267113086af0`.
The verified source distribution had 1,624 regular files and excluded local
data, build, temporary and installed runtime directories.

Hosted Linux exposed three packaging assertions that still reflected the
previous two-job CI workflow and unmarked dependencies. The revised tests
check the third pinned uv setup, binary-only locked sync and exact offline
installation of the verified wheel. They also check that Tornado and Pillow
remain constrained for HftBacktest and that reporting retains its Pillow floor
across the supported interpreters.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/46895722754/job/143511450714)

The first hosted Python 3.14 job validated and installed the wheel. The
test phase stopped during setup because the relative temporary parent was
absent on a clean runner. The workflow now uses the runner-owned temporary
directory. It imports the installed package in isolated mode and verifies
its location before pytest loads the checkout's test fixtures. Synthetic
worker commands use that same package location. The fresh-parent rehearsal
passed 105 tests with 16 optional skips and zero failures or errors. The
rehearsal includes persisted Stop while the installed Round 16 worker is
actively blocked. The verified wheel SHA-256 was
`c049fd222e526e7fb30cb937d42d5c366010f37c829477d6a9fb110a44ea007a`.
The Python 3.14 JUnit SHA-256 was
`9bbac69a75153c7d6e9a270c495b7d63a1daecae1bf72ec66758ad400328e24d`.
The managed Windows candidate uses the separately tested Python 3.13.17
runtime. Hardware acceleration and supported clean-host qualification still
require their own evidence.
[First hosted wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/46895722754/job/143511450655) · [CI workflow](../../../../.github/workflows/ci.yml)

Hosted Linux confirmed the corrected lane on `0b3f8d4`. The binary-only
sync, source comparison and offline local-wheel installation passed. The
process reported NumPy 2.5.5 and SQLite 3.53.1 and loaded the package from
site-packages. All 105 selected tests passed with 16 optional skips.
[Verified hosted wheel job](https://github.com/strmt7/simple_ai_trading/actions/runs/46901066745/job/143530482308)
