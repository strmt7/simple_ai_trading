# Audit exact Git additions for workstation paths

The publication check now distinguishes Git file headers from content inside
an added hunk. It preserves Git line boundaries, forces canonical prefixes
and disables color for the comparison. Diagnostics give the correct file and
line while withholding the matching value. Reserved migration paths use
case-insensitive matching for portable checkouts, including the reserved
directory entry itself.

Two baseline cases reproduced incorrect handling of added text. The final
eight-case suite passed on locked Linux Python 3.11 and on Python 3.13,
including real staged diffs and binary additions. The published recovery
range also passed the revised gate. [Verification record](evidence.json)
