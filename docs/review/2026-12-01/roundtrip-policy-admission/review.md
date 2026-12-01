# Bind Spot roundtrip openings to the enrolled loss policy

Two offline reproductions showed that the first Spot roundtrip leg and a second
BUY could transmit with no activated loss policy. The gateway now evaluates
the retained ordinary cash ledger under the existing policy and records the
admitted head digest in the same journal transaction as the UNKNOWN revision.

After SDK throttling, the gateway checks the pending operation and revision,
the recorded digest, the current policy and the cash ledger. It also checks
preflight age, market scope and the captured Pause epoch before sending. A
reservation denial leaves the previous journal revision intact. A later denial
retains UNKNOWN for reconciliation.

Legacy roundtrip records remain readable. A legacy first leg can acquire the
current policy binding when preparing a second BUY. An owned second SELL uses
its receipt and closing guard during Stop, including when opening policy is
unavailable. The local tests cover missing and stale policy evidence, loss
after reservation, enrollment loss during throttling and the legacy paths.

The risk calculation uses retained ordinary cash in the approved quote unit.
Roundtrip asset movements and residual inventory still need qualified valuation
and accounting before they can contribute to the loss budget. Native account
qualification remains a release gate. [Verification record](evidence.json)
