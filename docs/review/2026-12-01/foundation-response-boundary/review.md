# Foundation worker response validation

The supervisor released its request lock before validating the reply. A worker
that returned a stale ID, incorrect PID or malformed prediction could remain
available to the next request. Some malformed values also passed numeric
conversion, including Boolean closes and nonfinite numbers.

The supervisor now validates the response while it owns the request lock. It
checks the request ID, worker PID, prediction shape, finite numeric values and
elapsed time. The response buffer applies its limit to UTF-8 bytes. Protocol
faults reap the owned child before unlocking. A correlated inference error
remains eligible for the caller's bounded restart.

Twelve synthetic cases reproduced the gaps. The affected Linux suite passed
113 tests with five Windows-only skips and covered all 30 changed executable
lines. The regressions use owned local children with synthetic replies.
