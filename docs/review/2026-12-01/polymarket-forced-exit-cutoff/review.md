# Honor the Polymarket forced-exit cutoff during model work

Synthetic supervisor tests reproduced two delayed owned-close paths and one
late acquisition. The model loop now samples the cutoff after discovery,
bounds decision waiting by the cutoff, and shortens the next loop delay when
the cutoff arrives sooner than the polling interval. The owned gateway
rechecks the opening cutoff at dispatch against both elapsed and wall time.
An already in-flight owned reduction keeps its existing authority.

A decision can contain only one action group. The supervisor revalidates the
decision before counting it or forwarding it, and rejects a mixed lock and
sale even when a test fault injects the second group after construction.
These tests use synthetic decisions and owned venue fixtures. The runtime
file is bound by the existing implementation manifest. This revision needs
fresh qualification before a production grant can cover it.

The focused suite passed 513 tests and covered all 27 changed application
lines.
[Verification record](evidence.json)
