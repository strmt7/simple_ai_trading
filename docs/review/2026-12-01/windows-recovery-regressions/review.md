# Exercise owned execution and recovery in Windows CI

The Windows Python 3.11 workflow now runs eight owned-execution and recovery
test files after the native and packaged smoke checks. They exercise explicit
opening and close recovery, retained Spot roundtrip evidence, worker teardown
and repeated handle and memory checks. Four of those checks use Windows process
counters and are skipped on Linux.

The exact new test selection passed 254 tests in a separate locked Linux
Python 3.11 environment, with the four platform skips. The preceding hosted
Windows job passed native UI startup, clean bundle installation and launch, and
its existing terminal regression tests. The expanded Windows step requires its
own hosted result. [Previous hosted Windows CI](https://github.com/strmt7/simple_ai_trading/actions/runs/46718909269/job/142898588697)

[Verification record](evidence.json)
