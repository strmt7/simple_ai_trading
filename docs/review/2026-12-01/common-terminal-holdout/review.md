# Freeze a common source-clock terminal holdout before candidate search

Two candidates built from the same 500-candle fixture reserved different
terminal windows because their labels required different future horizons.
The short candidate's validation included source minutes 399 through 403.
Those minutes also appeared in the long candidate's final holdout. The
normal `train_for_objective` path reproduced the overlap.

The suite now reserves a single terminal candle interval before it generates
any candidate labels. The initial grid, local search, ensembles and baseline
gates receive only earlier candles. Candidate labels have to finish in that
development prefix. After selection, the winning candidate uses the earlier
candles for feature warmup and scores only rows within the reserved suffix.

The terminal report binds the raw interval as well as the actual scored rows.
The existing one-shot ledger still uses the scored row bounds. A regression
changes only terminal-period prices and verifies that development windows and
scores stay identical while the final row digest changes. Source-clock
validation rejects repeated, unordered and ambiguous close times.

The focused training and model readiness suites passed 200 tests and covered
all 29 changed application lines. Wider cross-run reuse of the raw interval
and real model qualification require separate evidence.

[Verification record](evidence.json)
