# Preserve identified Spot fills during roundtrip recovery

Previously, a later observation could replace an identified fill if aggregate
quantity, cash and asset-specific fees did not regress. Five offline regressions
reproduced replacement of a trade ID, quantity, price, commission or fee asset
when the order reported more execution.

The paired journal now checks each previously observed trade ID and its exact
quantity, price, commission amount and fee asset before committing a newer
revision. Decimal formatting, ID representation and fill ordering may change.
Legacy observations without trade IDs retain their aggregate checks and can gain
identified evidence. A contradictory observation leaves the original revision
pending for reconciliation.

The affected journal, CLI, opening policy and close-recovery scope passed 340
cases with three Windows-only skips and coverage of all 15 changed executable
lines. Actual account receipt and paired loss-policy qualification remain open.
[Verification record](evidence.json)
