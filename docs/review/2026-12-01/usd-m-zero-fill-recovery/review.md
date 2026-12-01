# USD-M zero-fill close recovery

`recover-close` can resolve an enrolled one-way reduce-only USD-M order after
retaining exact terminal evidence of zero execution. It rechecks the inspected
scope and evidence digest, ownerless Stop, the original owned lot, and the
absence of a close ledger projection for the client ID. The receipt and the
resolved intent commit in one transaction. The result reports the original
remaining quantity and whether a ledger projection was applied.

The shared applier keeps the Spot entry point for receipt-backed cumulative
fills. USD-M recovery with nonzero execution requires asset-qualified cash and
owned-lot accounting. Those intents remain UNKNOWN. Guided native selection,
account qualification, lost-owner migration and explicit rearm remain open.

The affected suite passed 865 tests with 3 platform or dependency skips.
The CLI cases use synthetic USD-M responses through the owned read worker.
They cover long and short zero-fill closes, repeated application, a filled
order, changed inventory and a conflicting partial projection. The checks
compare ledger bytes and Stop state before and after each application.
[Verification record](evidence.json)
