# Foundation worker request deadline

The foundation-model supervisor now uses one monotonic deadline for a request's
pipe upload and reply. It admits one outstanding request and bounds the
request size, response backlog, and retained diagnostic lines. On a timeout,
it terminates and reaps the owned child before closing the input stream. This
avoids waiting on a buffered writer that is blocked by the same child.

Three synthetic process regressions reproduced failures on the earlier code.
They simulate a child that never reads, a child that never replies, and a reply
that misses the combined deadline. A timely reply still returns its original
values. The affected local suite passed 137 tests. Hosted Windows CI now includes
these worker cases alongside the native bundle check.

Accelerator performance and the independent execution gateway require their
own evidence. [Verification record](evidence.json)
