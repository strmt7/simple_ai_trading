# Hosted CPU and package qualification

The application tree at `59cccdb5060029742cebe9bdf56b91594a299350` passed the
hosted Windows Python 3.11 checks, including the native UI, installed beta bundle,
owned worker startup and position transactions.
[GitHub Actions](https://github.com/strmt7/simple_ai_trading/actions/runs/46681926842)

That Linux run passed 10,962 tests, skipped 98 and reported 12 failures. The
starting run had 65 failures. All 30 changed application lines in the GitHub
comparison were covered. Ten failing cases require original retained inputs,
one is the provenance audit and one was the CFB registry check. The follow-up
CFB check passed locally against its original publication snapshot.

A fresh Linux environment installed the wheel from the locked dependency hashes.
The installed CLI and owned worker started successfully. Both POSIX launchers
passed their help smoke checks. A rebuild from the source distribution matched
all 592 wheel entries, and all 586 packaged application entries matched the
published source files.

The recovery and control suite passed 264 tests with two skips. The Foundation
suite passed 113 with five Windows-only skips and covered all 30 changed
executable lines. Local process probes preserved all 32 competing position
writes and returned all pipes and threads across 24 Foundation start-and-stop
cycles. An interrupted initial journal publication left the active path
available for a clean retry.

The final exact-file archive check passed 429 cases. One existing case still
requires the original Binance stock-token reference response. The updated
archive fixture checks Git tree entries before restoring declared paths.

The strict provenance audit still flags 370 tracked paths under `data/` and
one older benchmark specification. The canonical registry binding verifies 206
observations, 65 hypotheses, 37 historical scoped mechanisms and zero qualified
stable edges. Accelerator tests, independent execution supervision and
authenticated account lifecycle qualification remain open.
