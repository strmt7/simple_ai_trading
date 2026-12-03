# Validate close evidence before finishing a committed ledger replacement

An application retry could publish unfinished ledger projections before rejecting
a stale evidence digest. The failure reproduced after child exit immediately
after the SQLite commit and after publication of the first file.

Application now validates the original request, retained terminal evidence and
expected digest under its existing SQLite writer transaction before running
paired recovery. A stale selection preserves the journal and both files. A
matching retry completes the committed projection, reuses the application receipt
and leaves Stop latched. [Verification record](evidence.json)

## Check close source eligibility before projection recovery

A matching digest can identify a close whose cash prerequisites remain
unmet. With an unrelated committed position change awaiting publication,
both a positive USD-M receipt and a Spot close lacking its native opening
cash receipt previously finished publishing the change before returning an
application error.

The stopped writer now checks those source prerequisites in the same
callback that checks the digest. The existing SQLite `BEGIN IMMEDIATE`
serializes the check and prepared recovery with other writers on that
database. [SQLite transaction semantics](https://www.sqlite.org/lang_transaction.html#deferred_immediate_and_exclusive_transactions)

The synthetic failures preserve both
projection files, the prepared journal entry and the Stop state. A later
eligible transaction can finish that prepared change. A valid zero-fill
USD-M close can finish the same kind of publication and resolve its own
intent without recording an inventory fill.
[Operator procedure](../../../RUNTIME_CONTROL_STORAGE.md#local-operator-command)

The recovery suite passed 648 tests on Python 3.13 with two Windows-only
process-counter skips. The focused close and paired-transaction scope
passed 184 tests each on locked Python 3.11 and the installed Python
3.14 wheel, with one skip each. Tests covered all eight changed
executable lines. The two offline distributions matched the staged
application sources. The legacy terminal receipt digest and generated
Windows command metadata reproduced their prior bytes.

| Reviewed source or artifact | Git blob or SHA-256 |
| --- | --- |
| `binance_close_application.py` | `2db8b082ff1e116a7c1b55b42043efe1e5e7eaaa` |
| Offline wheel | `450406086666bb934b2de5e3f3ea72c4251c8547064b487471d33ef11b9794da` |
| Offline source archive | `491b27191db2a38fa31a8ea259bda5a260093eb0d94bd0afa7277ab726a8829d` |
