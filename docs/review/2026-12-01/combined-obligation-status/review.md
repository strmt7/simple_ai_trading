# Report concurrent execution obligations from one local snapshot

The compact status previously surfaced only the first entry-block reason.
An unresolved opening could therefore hide an independently unresolved close.
The regression creates both through their normal journal preparation paths.

Compact status now observes the open projection and all three journal counts
under one read-only SQLite snapshot. It emits exact pending opening, close and
roundtrip counts when the journal can be read. The native Overview displays
Multiple pending when more than one category is active. A prepared projection
can leave the ledger unavailable while the journal counts remain observable.
A missing projection after recorded opening history also reports unavailable.

The combined regression suite passed 547 tests with three Windows-only skips
and covered all 209 changed Python lines in the comparison. The exact final
status and portable-path checks passed 16 tests. The C++20 presentation tests
passed, including the new native label. [Verification record](evidence.json)
