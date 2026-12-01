# Preserve prepared position replacements during status and adoption

Four offline regressions reproduced side effects of local diagnostics and
execution adoption. Status could finish publishing an interrupted position
replacement. Adoption could publish the same replacement and then reject the
snapshot. A journal that disappeared during existing-store adoption could also
be recreated before the adoption failed.

Compact status derives the position count and file presence from one read-only
snapshot. A prepared replacement produces unavailable status while its journal
and both projection files remain untouched. Existing-store adoption opens the
original journal without creation and rejects a prepared replacement. Normal
position recovery still publishes the committed pair. Adoption can then use
the applied snapshot and leaves the controller's existing Stop state intact.

The combined regression suite passed 592 cases, with three Windows-only skips
and coverage of 99 of 101 changed executable lines. The tests include forced
child exit after a receipt commits and replay of the retained projection.
[Verification record](evidence.json)
