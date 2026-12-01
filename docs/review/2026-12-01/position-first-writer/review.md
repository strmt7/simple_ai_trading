# Concurrent first position writes

The Linux CI failure in the competing position-store test exposed an empty
SQLite file between connection setup and the first schema commit. A second
writer could observe the file, acquire the writer lock first and reject it
before the first writer could initialize it. The regression pauses the first
writer immediately after its SQLite connection opens and completes a second
write before letting the first continue.

The journal now commits the initial schema in a private directory on the same
filesystem. One no-replacement operation publishes it at the active path.
Competing writers use the winner's journal. Existing empty or corrupt journals
still reject writes and retain their bytes. The separately committed schema
also survives a failed first ledger mutation.

Linux tests cover the race, rejection of existing invalid journals, paired
ledger recovery and explicit execution-storage enrollment. The Windows smoke
now includes the position transaction suite to exercise the native rename.
The checks use temporary synthetic positions and local SQLite files.
