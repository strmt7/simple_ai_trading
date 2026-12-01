# Apply exact terminal zero-fill openings under Stop

The opening operator can now resolve a retained terminal Spot or USD-M receipt
with zero fills. An explicit application names the original client order ID and
the inspected scope and receipt digests. It verifies the original enrollment and
ownerless Stop, then checks the exact request, receipt and any prior application
inside the SQLite writer before repairing a pending projection.

The receipt and resolved intent commit together. Existing inventory and realized
ledger files retain their bytes. When the first open projection is absent and
the journal has no prior live opening history, the paired transaction publishes
an empty initial open projection. A conflicting local position, exchange order
or nonzero fill blocks application. The original intent identity stays consumed.

Selected read-only inspection exposes a committed receipt after an interruption.
An exact retry completes publication without creating a position, loading
credentials, contacting a venue or rearming the runtime. Missing or changed
application receipts and ambiguous original intents fail closed.

Two baseline cases reproduced the missing action. A focused recovery suite passed
461 tests with three Windows-only resource-counter skips and exercised all 142
changed Python lines. The regenerated Windows command contract passed Python
parity and a local C++20 compile check. [Verification record](evidence.json)
