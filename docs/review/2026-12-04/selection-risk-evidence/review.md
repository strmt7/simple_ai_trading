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

## Recorded trials and terminal score caps

An accepted header could previously conceal more scored candidates than
effective trials, a negative penalty, or a score that disagreed with the
stored development and terminal results. The validator now checks a recorded
finite candidate count against the trial total and requires any reported
penalty to be finite and nonnegative.

When a report records the development score, readiness, Model Lab and
financial checks verify both caps. The selected score is the lower of the
development and terminal scores. The deflated score is the lower of the
penalized development score and the terminal score. Reports from before
the development field was added continue through their applicable checks.
The AI precheck verifies the original report and keeps the existing compact
prompt for a complete accepted fixture.
[Terminal score cap introduction](https://github.com/strmt7/simple_ai_trading/commit/e418a8299) · [Current producer](../../../../src/simple_ai_trading/training_suite.py)

Hosted CI on `2ed60a991` passed 12,144 Linux tests, skipped 99 and reported
eight failures for the previously recorded historical inputs. Its failure
identity digest matches the known set. The hosted changed-line coverage,
Windows native smoke and Python 3.14 wheel smoke passed. The separate Ruff
job flagged a changed formatting range. The ranges were corrected and the
same Ruff formatter comparison passed locally against both parent revisions.
[Hosted Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/47252211609/job/144778277903) · [Ruff job](https://github.com/strmt7/simple_ai_trading/actions/runs/47252211579/job/144770530748)

Fourteen regression checks reproduced acceptance of contradictory details on
the parent revision. Source Python 3.13, locked Python 3.11 and installed
Python 3.14 each passed all 348 tests. The checks exercised all 37 changed
executable lines. The wheel matched 613 application modules from the source
archive, including the six changed modules. The accepted prompt retained the
SHA-256 recorded above, and the financial fingerprint fixtures passed.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `96341f498e1d1b614d2618dc34547ad66da57508b929b3585ec39bb339f2edfc` |
| Source distribution SHA-256 | `3ede6d12c6f62dd7dfea2821ed81aa78fe1199c3beedbe8d7b238d66184e2c02` |
| Shared evidence blob | `fc03e8bf86e964cd1b3cae8674ee174d63116f1a` |
| Model readiness blob | `37ca544f35e2e891324db804d13a550462df16af` |
| Model Lab blob | `a24050206f1f13aede61b0b3296ef7a8704caf7a` |
| Financial sanity blob | `f70c93735eeca7d2b26fa0869dc4d8203bd82600` |
| AI review blob | `8ac906382d7fc87f835bbb69ac87f224d6fc7edb` |
| Training suite blob | `0948cbfcc4769752630ca2ed5c2d5400643e65e3` |
