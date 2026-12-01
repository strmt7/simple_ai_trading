# Retain unresolved obligations through legacy Stop

Both the legacy Stop command and the worker's terminal transition could report
`STOPPED` with an unresolved opening and an empty position projection. They
now check the existing journal barrier before publishing completion. Repeated
Stop calls retain `STOPPING` and report the pending intent. A fresh empty store
still stops without creating a journal, and a paper worker can reduce its
owned position before reporting the remaining obligation.

Paper startup, reconciliation and teardown use a validated snapshot of the
opening projection. An invalid projection keeps the available paper venue
observations and reports the ledger error without inferring which lots it owns.

Zero-fill opening application also rejects a conflicting native order when a
legacy lot uses different capitalization for the same symbol and product. The
regression exercises the operator command and verifies that the retained
receipt and Stop state survive the rejection.

The focused suite passed 370 tests with one platform skip and covered all
22 changed application lines.
[Verification record](evidence.json)
