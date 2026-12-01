# Reconcile a validated open-position snapshot

The local reconciliation reader previously checked the open projection and
loaded its positions through separate operations. Duplicate JSON fields and
duplicate position IDs could pass the integrity check and reconcile by
quantity. An oversized integer could abort the report during conversion.
Seven offline cases reproduced validation and reporting defects across
reconciliation, lifecycle planning and compact status.

Reconciliation and lifecycle planning now validate and load the same bytes
from one position transaction. Duplicate fields, repeated position IDs and
unrepresentable amounts produce ledger integrity errors. When the local
ledger is invalid, reconciliation preserves any observed exchange exposure
and classifies the ownership comparison as unavailable. Market identity
separates Spot positions and USD-M exposure even when quantities match.
Compact status uses the same validation in its read-only transaction, and
lifecycle close checks report unavailable inventory through the ledger error.

The combined regression suite passed 657 tests and covered 175 of 178 changed
application lines. The expanded Windows CI selection passed 414 tests on Linux
Python 3.11, with the four Windows-only resource cases skipped.
[Verification record](evidence.json)
