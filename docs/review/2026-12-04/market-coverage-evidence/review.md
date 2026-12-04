# Market coverage evidence

## Signed model readiness

The saved candle and L2 replay reports use integers for counts and finite
numbers for measured fractions and durations. SQLite candle coverage must
stay between the configured minimum and one. Gaps must stay between zero
and the configured maximum. An L2 report must record integer zero for
sequence gaps, crossed books and invalid events. Malformed integrity
warnings produce a blocking check that names the field.

1. Start with a retained model that passes the applicable candle and replay
   checks. Confirm readiness reports the same symbol, counts and duration
   when loaded through the installed command.
2. Replace a count with a fraction, text, or a boolean. Check that the gate
   names that field and blocks startup. Repeat with negative candle gaps,
   candle coverage above one, and timing metrics encoded as text.
3. Exercise an empty JSON array, an in-memory tuple, a hard warning, a
   scalar, and a list containing a nontext warning. An omitted or null list
   remains readable for older artifacts.

All 24 malformed cases failed on the parent revision. Source Python 3.13,
locked Python 3.11 and installed Python 3.14 each passed all 424 tests, with
all 34 changed executable lines covered. The built wheel matched 614
application modules from the source distribution. The test scope included
the candle producer, model promotion, financial checks and three installed
CLI paths. Live causal utility, capture provenance and physical Windows
acceptance are tracked in the corresponding release gates.
[Release implementation guide](../../../RELEASE_IMPLEMENTATION_GUIDE.md#5-qualify-evidence-and-models)

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `03b646e8b6b2674529210d31165f9f584d6d7f4c3e57ce3372c1d98c85b5a414` |
| Source distribution SHA-256 | `07264b8b60912414f507e05be65ad887bbd7d5c9fa7ea008ad0892c14536a155` |
| Model readiness blob | `e761b29041bf3c4708b9d7b1a000311b9452ce3d` |
