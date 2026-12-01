# Polymarket admission across durable Pause and Resume

An external Pause and Resume can both commit between control polls. The
supervisor now reads the enrolled lease and its Pause epoch before evaluating
a model decision. It checks the epoch at completion and at the existing order
admission points, including after the provider's source check. A current model
decision can proceed after Resume. An earlier decision loses admission.

The heartbeat service also checks the state and lease ID in the snapshot it
reads after renewal. A Stop or lease replacement committed between those two
operations triggers shutdown on that poll.

Eight tests reproduced the issues against the previous source using the real
local control database and simulated venue outcomes. The cases include Pause
before evaluation, a transition during evaluation, Pause and Resume after a
decision returns, and a transition while preparing an order. Late rejections
leave an explicit unsent disposition if the gateway has reserved the order.

The existing owned-close and persisted Stop recovery checks are part of the
affected suite. Independent session supervision and universal writer coverage
remain separate release requirements. [Verification record](evidence.json)
