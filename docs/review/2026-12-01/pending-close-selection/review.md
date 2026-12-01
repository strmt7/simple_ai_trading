# Local pending close selection

`recover-close --list-pending` enumerates unresolved client IDs from the
existing scoped journal. It reads a snapshot and returns up to 64 IDs with
an explicit continuation cursor. Operators then inspect a selected ID to
validate its exact request and obtain the digests used by collection and
application.

The CLI cases verify sorted pages, resolution removing an ID, byte-preserving
listing, malformed journal rejection and option admission before storage access.
The installed app and its CLI share the generated command contract. The local
affected suite passed 875 tests with 3 platform or dependency skips.
[Verification record](evidence.json)
