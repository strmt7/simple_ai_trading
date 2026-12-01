# Share terminal receipt validation with inventory readers

The hosted Linux comparison for the margin-asset change exposed 49 failures
in the opening and closing inventory suites. Local reproduction found the
same set. The inventory readers compared retained receipts with an independent
dataclass serialization that added an empty field to older receipt formats.
[Hosted reproduction](https://github.com/strmt7/simple_ai_trading/actions/runs/46718909269/job/142898588138)

Opening inventory now uses the opening recovery validator. Closing collection,
inspection, application and inventory use one closing receipt validator. The
validators preserve the canonical bytes of receipts without a reported margin
asset. Inventory compares every available USD-M margin field with the supplied
instrument units, including pages where some fills omit the field. Matching
units preserve the separate native fee and reported PnL fields. Conflicting
units leave the unresolved intent and receipt available for reconciliation.

The Windows recovery lane includes both inventory suites. Its exact ten-file
selection passed 332 tests on locked Linux Python 3.11, with four Windows-only
checks skipped. The combined recovery and operator suite passed 806 tests with
four skips and covered 308 of 309 changed Python lines.
[Verification record](evidence.json)
