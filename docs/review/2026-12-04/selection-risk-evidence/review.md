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
[Shared selection-risk evidence](../../../../src/simple_ai_trading/selection_risk_evidence.py) · [Training report](../../../../src/simple_ai_trading/training_suite.py)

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

## Overfit diagnostics

The training suite measures rank reversals across its selection and validation
panels. It records the fraction under the historical
`probability_backtest_overfit` field. The promotion policy sets its upper
limit at 0.50. Model Lab, readiness, and financial acceptance now apply the
same checks to the saved report. An available diagnostic requires an
affirmative boolean verdict, finite numeric values satisfying
`0 <= observed <= limit <= 0.50`, and an empty rejection reason. AI review
validates the full report before provider preflight and keeps its compact
selection-risk fields typed.

The current search guard requires a measured result. The original producer
sometimes recorded a passing skip when comparable scores were unavailable.
Readiness and Model Lab preserve that historical shape and accept earlier
reports without a diagnostic when the current method is absent. Financial
acceptance continues to require a diagnostic record in a Model Lab report.
[Original producer](https://github.com/strmt7/simple_ai_trading/commit/0542079da) · [Distinct candidate profiles](https://github.com/strmt7/simple_ai_trading/commit/704fa4ea4)

Bailey et al. describe a broader combinatorially symmetric cross-validation
procedure. The Arian et al. preprint compares several out-of-sample methods
in a controlled financial simulation. The release procedure requires the
two-panel check, chronological fold evidence, and sealed terminal holdout
independently for current artifacts.
[Bailey et al.](https://scholarworks.wmich.edu/math_pubs/42/) · [Arian et al.](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4686376)

The retained affiliation-archive and author-preprint page receipts have
SHA-256 digests
`9938458a90a900de6e7b43418fddc0b3fbc7b141c29f9163fa21c7753ed08923`
and `475edcba8b5d2e674f13cc1a1209875b8073c3fcef31afc73651143e25b009cc`.
Two 2026 publisher pages were unavailable for source verification.

1. Verify a current artifact contains an available, passing diagnostic and
   that the stored ratio stays within the configured maximum.
2. Change the ratio to a negative, a boolean, or text. Raise the stored
   threshold above 0.50 or add a rejection reason. Verify promotion and
   financial checks block and review stops before provider preflight.
3. Confirm the original affirmative skip remains readable and a skipped
   diagnostic from the current producer blocks acceptance.

Fifteen cases reproduced incorrect acceptance on the parent revision. Source
Python 3.13, locked Python 3.11 and installed Python 3.14 each passed all 366
tests. The test scope covered all 43 changed executable lines in the coverage
gate. The built wheel matched 613 application modules from the source
distribution. The accepted prompt retained the SHA-256 recorded above and
the financial fingerprint fixtures passed.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `f9cde67362da0b6e5173ce92768ef6f0b9e16d1fa4eb4ca074eefe508d49106a` |
| Source distribution SHA-256 | `82d7d43ca5ec4d1c8be72428425ffc363f04e039200dec8d073ab9531efdf056` |
| Shared evidence blob | `b8977a91729e7db492b693bb8292f5400177311e` |
| Model readiness blob | `92585555cc71f8258627903db8bc1fdd2e3212a7` |
| Financial sanity blob | `a13554f168480e5079aca047dcf4bf34584a8259` |
| AI review blob | `a809d30264d8ace138059c82570bb02eb342ffca` |
| Training suite blob | `7a7f768ee564ab0935d59515e19501110fbfd9fb` |

### Retained split evidence

The current diagnostic must account for both selection-to-validation and
validation-to-selection directions. The comparable candidate count must be
an integer between three and the effective trial count. The observed fraction
must equal the number of reversal verdicts divided by two. Each retained row
must use a distinct direction, identify a valid winner index and agree with
its recorded out-of-sample rank. A rank below 0.50 counts as a reversal.

The accepted historical summary remains readable when it omits split rows.
When it retains counts, the stored fraction must reconcile with them. When
it retains rows, the directions and reversal verdicts must reconcile with
the recorded totals.

1. Generate a report with finite candidate scores on both panels. Confirm
   the producer and promotion checks agree on the measured fraction.
2. Change the candidate count, reported fraction, split count, one winner
   index, one rank or one reversal verdict. Confirm the saved evidence
   blocks acceptance and the financial check identifies the inconsistent
   field.
3. Retain the summary with a known older method. Verify agreement at
   the 0.50 boundary and rejection if the reversal total changes.

Fourteen cases reproduced incorrect acceptance on the parent revision. Source
Python 3.13, locked Python 3.11 and installed Python 3.14 each passed all 380
tests, with all 53 changed executable lines covered. The built wheel matched
613 application modules from the source distribution. The accepted prompt
retained the SHA-256 recorded above and the financial fingerprint fixtures
passed.

In a deterministic CPU exercise with 1,000 candidate sets, the saved report
accepted all 608 measured cases at fractions 0 or 0.50. It declined all 388
cases at 1.0 and all four cases with too few distinct comparable candidates.
The decisions matched the producer throughout.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `e9829c7cd3087266a31b63c9b8af09bed01c086bbd90ff46e97ca5a8f86ea232` |
| Source distribution SHA-256 | `1d632bb9e92ea6eafbe003c719f4eb89b096d40ef35fd061cf14f6a3f4b77d42` |
| Shared evidence blob | `e2bef87b9489dc1105908fff80fedb0260a3cdb9` |
| Training suite blob | `4e846ec580b85806694c180d1e30fc9d73736cbb` |

## Code ownership

The selection-risk module owns the trial, score-cap and overfit contracts.
Training, Model Lab, readiness, financial checks and AI review use it
directly. The model evidence module supplies shared numeric readers,
terminal result checks and walk-forward evidence. The terminal ledger can
load that module independently of selection risk.
[Selection risk](../../../../src/simple_ai_trading/selection_risk_evidence.py) · [Model evidence](../../../../src/simple_ai_trading/model_evidence.py)

An AST comparison matched all 21 classes, functions and constants across
the extraction. A separate import check verified the terminal ledger's
independence and confirmed that readiness loads the selection-risk module.

Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed all 380 tests. The changed-line gate covered all 151 executable
lines. Matching the wheel and source distribution verified 614
application modules. The accepted prompt fingerprint and the financial
fingerprint fixtures passed across the extraction.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `1a6a5382020465f58bf2e471a754dec35ccf404c144899c731654b683c361cd2` |
| Source distribution SHA-256 | `29c0572799e5fecb77814d6c3b2e54139af5135201d85abc878bfaeb9dd33d96` |
| Shared numeric and walk-forward evidence blob | `fc3f53c7633f279ea61f90d7b9b0fbb323602f4e` |
| Selection-risk evidence blob | `984d620c840db8788b90e70165348ca97598991e` |

## Candidate search metadata in saved models

The candidate search check requires an integer candidate count, a text
label identifying the selected candidate, and a finite numeric score.
Loading a saved model uses legacy defaults for unavailable candidate
evidence. Readiness applies the same type checks to a model already in
memory. A policy that requires candidate search blocks when those fields
cannot support it. An optional candidate search still reports a warning.

The regression cases covered fractional and textual counts, a numeric
candidate label, and boolean and textual scores. Each case was exercised
both in memory and through the saved model path. The saved model cases
started with verified terminal fingerprints from a valid model.

All ten malformed cases reproduced incorrect acceptance on the parent
revision. Source Python 3.13, locked Python 3.11 and installed Python 3.14
each passed all 393 tests, with all 11 changed executable lines covered.
The built wheel matched 614 application modules from the source distribution.
The accepted prompt and financial fingerprint fixtures passed.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Wheel SHA-256 | `2e255982231bee788a4495497d10057737008683c7ba875e4c44ce7ed41b694a` |
| Source distribution SHA-256 | `859a57fc257c381b4e737dd3c15879f28d7b1e5a74a3b8dd1b6fd6403db2c177` |
| Model loader blob | `c81c6187fbeb115e733d7d5e5ec161bda69e1441` |
| Readiness blob | `4770cb78a191ef5f0c6dace07238511fde209fda` |

## Check review prompt size before provider preflight

An eligible report can still exceed the complete prompt's character limit.
Review now applies that limit before capability or model provenance checks.
The blocked report records the size diagnostic and verifies against the
original Model Lab report digest.

1. Add 20,000 characters to the diagnostics of an otherwise eligible Model
   Lab result. Count capability, provenance and generation calls. The
   parent made one capability check and one provenance call. The candidate
   made zero calls and wrote a blocked result.
2. Load the blocked artifact with its expected original report and verify
   its persisted digest. Run the existing admitted review, provider error
   and financial precheck cases.

Source Python 3.13, locked Python 3.11 and installed Python 3.14 each
passed 51 cases with zero failures, errors or skips. All four changed
executable lines had coverage, and 617 Python modules agreed across
the package archives.

| Verification artifact | Digest |
| --- | --- |
| Review module Git blob | `caae65c9ef2f5b5dad396123f587a1459ff8a64f` |
| Baseline JUnit SHA-256 | `ead720c6a32e82d09f7708f4cd1023642280297f34e024ab6cd48997ad93e22c` |
| Source JUnit SHA-256 | `194993d237b3e6c00999021c18b719abe5cd31ab32c1935d711475b59a71af1b` |
| Locked Python JUnit SHA-256 | `e71933ca5370e982fa4addf8cd245788b4c81b61e3c32376d62568f042de5b83` |
| Installed Python JUnit SHA-256 | `db12b1747e17bec985b0d279081d6a1abeb992b97df23f39fc6e2d6cd097552f` |
| Wheel SHA-256 | `a23c778c47fac10689081618e315ed4d16fcbfc0440f2fc801c465b500135ec4` |
| Source distribution SHA-256 | `a0e60a01d94c52d6ef67457639e0624b949b515acb71d99a6d13a874f03bb73b` |
