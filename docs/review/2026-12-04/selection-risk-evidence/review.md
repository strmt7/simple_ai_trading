# Selection-risk evidence admission

Model readiness previously accepted a boolean or textual deflated score and
truncated fractional trial counts. The financial check accepted some of the
same fields, so an invalid report could reach AI provider preflight. Model Lab
could accept the reported verdict before inspecting the numeric summary.

The four paths now read one typed selection-risk summary. Promotion requires
an affirmative verdict, a positive integer number of trials and finite
positive selected and deflated scores. The deflated score must be at most the
selected score, consistent with the training penalty and later terminal cap.
The financial check reports the offending field. The AI summary preserves
valid values and marks invalid numeric fields as unavailable.
[Shared evidence](../../../../src/simple_ai_trading/model_evidence.py) · [Training report](../../../../src/simple_ai_trading/training_suite.py)

The original selection-risk report carried the numeric fields and a scalar
rejection reason. Readiness and review accept that report shape with an
omitted rejection list. Model Lab continues to require the empty list emitted
by the current producer. An explicit rejection reason blocks acceptance.
[Original selection-risk producer](https://github.com/strmt7/simple_ai_trading/commit/aafbc7c8c)

## Acceptance procedure

1. Reuse a candidate with valid terminal evidence. Verify all admission
   paths agree on the reported integer trial count and numeric scores.
2. Substitute boolean, textual and fractional values, or raise the deflated
   score above the selected score. Verify Model Lab and readiness decline
   promotion, financial checks identify the field, and AI review stops before
   provider preflight.
3. Repeat with the earlier report shape and compare the accepted prompt bytes.
   Retain the terminal evidence and source chronology independently.
   [Release acceptance](../../../RELEASE_IMPLEMENTATION_GUIDE.md#5-qualify-evidence-and-models)

## Verification

Sixteen regression checks reproduced incorrect acceptance on the prior
revision. The revised source Python 3.13, locked Python 3.11 and installed
Python 3.14 scopes each passed 332 tests. Coverage exercised all 57 executable
lines identified in the diff. The wheel and source archive matched across
613 application modules, and the wheel tests imported the five staged modules.

The accepted AI fixture produced identical prompt bytes. The stable financial
report fixtures also retained their exact fingerprints. Trial counts beyond
the exact float range are reported as integers so diagnostics retain the
recorded value.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `cd12e29576827b3ef684ccf6c6cd842bc6d0dda8fd837c2f6ba2c5883d7d6cbe` |
| Source distribution SHA-256 | `11dd96d8dcde3f876344712cdb6954a027128942e1e4190de5f049988268715a` |
| Accepted review prompt SHA-256 | `6e35a79e71cea206a5e02913443df85da853a8ad46ac0c8aa8f9c3d56c219981` |
| Shared evidence blob | `bb7f84301de79dd1cb27aef878f2074e67ff5081` |
| Model readiness blob | `763501a59474860ace90e8d4acb74114cd0e14e4` |
| Model Lab blob | `57ad7e55492857afb4acfca62dfa39f5ce701373` |
| Financial sanity blob | `99702f81228ddb649b1c80a08dc73bf3aca897ec` |
| AI review blob | `2d8c5142ebe0981048c4f89cc153bc160d715c66` |
