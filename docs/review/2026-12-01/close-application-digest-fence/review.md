# Validate close evidence before finishing a committed ledger replacement

An application retry could publish unfinished ledger projections before rejecting
a stale evidence digest. The failure reproduced after child exit immediately
after the SQLite commit and after publication of the first file.

Application now validates the original request, retained terminal evidence and
expected digest under its existing SQLite writer transaction before running
paired recovery. A stale selection preserves the journal and both files. A
matching retry completes the committed projection, reuses the application receipt
and leaves Stop latched. [Verification record](evidence.json)
