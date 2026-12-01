# Inspect an owned opening through the CLI and Windows Risk commands

`recover-open` reads the original scope, unresolved request and any retained
terminal receipt in one read-only SQLite snapshot. It validates the original
request and response before showing the client ID, instrument, digests and
reported fill amounts. A readable journal with no pending opening is a distinct
result from unavailable, ambiguous or corrupted evidence.

The command is registered in the generated Windows contract under Risk and
Owned opening recovery. The inspection is local and preserves pending position
replacements, existing journal bytes and the original request. Opening collection
through the operator command and terminal application remain separate stages.
[Verification record](evidence.json)
