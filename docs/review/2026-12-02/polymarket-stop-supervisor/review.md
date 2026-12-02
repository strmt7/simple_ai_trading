# Polymarket autonomous Stop verification

If an owned close timed out after local inventory cleared, the autonomous
supervisor could infer completion from an empty ledger. A failed close now
keeps verification pending until a subsequent Stop confirms timely flatness.
The operator-visible completion flag follows that result and the current
owned ledger. The existing finalizer still shuts down the stopped worker
and reports faults. The durable CLI checks the supervisor's completion
flag before completing its control lease.
[Durable control handoff](../../../../src/simple_ai_trading/polymarket_live_cli.py)

A decision wait now observes the operator Stop event and the existing
decision deadline. If Stop arrives while a provider is computing, model
dispatch ends and owned recovery can begin. The pending decision slot keeps
observing the older task so its result is discarded and its exception is
collected. The configured numerical process still follows its existing
shutdown and reap sequence. Already admitted writes can finish before
the supervisor takes over owned reductions.
[Task and executor semantics](../runtime-architecture/research.md#decision-waiting-and-worker-lifetime)

The reviewed application source is `polymarket_autonomous_runtime.py` Git blob
`6845b2215b9c63f40047aeb973d168b184b434ae`, at lines 416–428, 697–793,
808–846, and 1017–1170. The source review followed work from the synchronous
decision provider through the stop waiter, generation validation, outstanding
writer finish and close verification.

| Verification | Result |
| --- | --- |
| Regression before the fix | Two cases reported completion after one expired close, including one where the first attempt happened before Stop. A blocked provider kept the later case from reaching owned recovery within its test deadline. |
| Focused Linux | All 436 tests passed, with all 19 changed executable application lines covered. |
| Locked Python 3.11 | All 292 selected Windows-lane tests passed locally. The selection includes the three new supervisor cases. |
| Installed Linux wheel | All three supervisor cases passed from the locked wheel in a separate directory containing spaces and a percent sign. |

The wheel SHA-256 was
`6f01091f4f76ebfd099dd4532d7bd6258bcb5157b70ce013bbfbe869a780f615`.
The focused JUnit SHA-256 was
`80d84e96d4777f2e06f3ace2356dce171fb29ecbffb7500fa9697b45371f506d`.
The installed JUnit SHA-256 was
`7cb8eb821b35969dbe20026352ceda0f7936ac92c650a1b19798060b95abe141`.
The fixtures used private test ledgers and synthetic results.

The remaining installed-supervision acceptance includes a fault during
credentialed preflight, a restarted controller with an existing original
lease, and a stopped decision provider whose underlying process requires
separate termination. Verify the supported venue profile and actual installed
manifests for any later live authority.
[Release implementation guide](../../../RELEASE_IMPLEMENTATION_GUIDE.md)
