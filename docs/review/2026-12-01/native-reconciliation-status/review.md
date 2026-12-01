# Show local execution obligations in native Risk controls

Compact status now observes the existing journal through a read-only
transaction. It reports a pending opening, close or Spot roundtrip, an observed
absence of pending records, or an unavailable journal. The native Overview
shows this result in the Reconciliation row alongside the open-position count.
A zero position count can coincide with a pending order.

The native parser requires a complete field name and rejects duplicates.
Missing or future obligation values display as unavailable. Simulated native
sessions keep their simulation label. Six Python regressions exercise the real
compact command against local journals, including empty inventory alongside an
opening or roundtrip obligation. The native presentation tests exercise the
status labels, tones and field parsing.

Local status supports investigation through `recover-close --list-pending`.
Guided order selection, account reconciliation and broader native interaction
qualification remain open. [Verification record](evidence.json)
