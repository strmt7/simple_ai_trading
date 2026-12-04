# Candidate wheel and source archive parity

The portable builder accepted a current wheel with the earlier source archive
`d0c24ca80e80c3b660c187a69ccbdf5053a7e201fb1fc11d3b39ff0e18aff0a0`.
Both carried package version `0.1.0b1`. The archive omitted the wheel's
`binance_spot_roundtrip_cash.py` module. Its filename, size and version all
passed the original checks.

The builder and the installed Python 3.14 CI job now check each archive's
complete application module names and bytes against the checkout. The
source archive must also carry the checkout's exact `pyproject.toml` in
its expected distribution directory. Verification streams the compressed
archive once. Repeated entries, absent modules, changed content and
unreadable archives reject the candidate before a ZIP is created.
Additional test and documentation files in the distribution are valid.

The normal builder rejected the original mixed candidate at the changed
`autonomous.py` when the two manifests still matched. It subsequently
rejected a source archive with all 600 current module bodies and the
previous manifest. The valid inputs produced an 18-member portable archive.
The packaged Python artifacts matched the originals byte for byte. The
earlier archive and wheel also passed against their own original Git tree
`e7ec9d50904ef95491d81c940dd47700d9f131c2` with 599 modules.
The native fixture was a previously cross-compiled x86-64 Windows GUI executable.
This exercise covered bundle assembly on Linux. Native execution has its
own hosted and target-desktop gates.

| Final rehearsal artifact | SHA-256 |
| --- | --- |
| Current wheel | `0fb7960bc3529c9e71dea63aae07b2243e47f743450fd27bd478a6b9b5c9efde` |
| Current source archive | `7ee145cc67f4d0f38cf3b7d6a5bbf1c29cb1e02ca7f33231edcca3a35b60aa2e` |
| Local portable validation archive | `995cad8f1b0b628e24685f0687a19af98e5feceaaa4d3b273f6131fe8aad6a08` |
| Independently rebuilt wheel | `ebefd7bc946646e35fa318eb50b39b3a7cf6da6df2915b41f4d9ac47d1ade121` |

The wheel rebuilt directly from the supplied source archive had the same
606 member names and identical uncompressed contents, including its
metadata and RECORD. The separate ZIP digests above retain the actual
build results. The source archive's top-level `PKG-INFO` matched the wheel's
`METADATA` byte for byte, including its Python range and 37 dependency
entries. Metadata SHA-256
`622f1aa605beb50b74840fa1243305570ae722c422f224b7527e0ec44f9a22e6`.
Locked Python 3.11.18, Python 3.13.5 and installed Python
3.14.10 each passed all 103 packaging and development-contract cases.
All 36 changed executable tooling lines were covered.

During a simultaneous sdist build and default pytest invocation, discovery
entered setuptools' temporary copy of the test suite. It reported 1,019
collection errors. Every tracked Python test belongs to `tests/`. Default
discovery now starts there. A controlled duplicate-tree rehearsal selected
the checkout test once and preserved explicit-path selection of either tree.
The native C++ presentation tests retain their separate build and runner.

The full local Python 3.13 suite reported 11,459 passes, 91 skips, nine
failures and zero errors. Eight cases require the previously identified
original study inputs. The ninth explicitly checks that the current
commit, index and working copy agree on `pyproject.toml`. It detected the
staged discovery setting, then passed on clean `348183af8`. The staged
JUnit SHA-256 is
`fa887fff8e8c973ca8e635c72d7e13f772a4c2dc2ef3b8fb9ddc86cdeae3de7a`.

Hosted Linux at `348183af8` passed 11,427 cases with 98 skips, zero
errors and the same eight original-input failures. Windows passed its 840
terminal and recovery cases and 312 Polymarket cases. Installed Python 3.14
passed 126 cases with 16 optional skips.
[Hosted runs](https://github.com/strmt7/simple_ai_trading/actions/runs/46950849125)

A separate omission rehearsal removed only the top-level `PKG-INFO` from
the valid sdist. The builder still accepted it. Require and compare core
package identity in the normal bundle and installed-wheel checks.

| Reviewed path | Code examined | Git blob |
| --- | --- | --- |
| `tools/release_metadata.py` | Distribution names, module map, wheel member and streamed source comparisons | `b4a578cebe30ec14f8448793411f81bf8ea614ff` |
| `tools/build_windows_beta_bundle.py` | Complete support list, validation order, archive creation and cleanup | `c9b25efbd7cb3c7bbf468f98de80bd22bf0dd107` |
| `tests/test_release_workflow.py` | Actual archive fixtures, package mismatch and normal builder tests | `da01e44ef9f1981fc767cdbae5939e94930dffd7` |
| `.github/workflows/ci.yml` | Locked installed-wheel build, both archive checks and runtime import path | `8c241423c423ace4c416ee66d319075fddc0d04e` |
| `pyproject.toml` | Test discovery, installed package and build configuration | `43d62d44742d8850873c209cc499c31062792980` |

[Publisher research](../runtime-architecture/research.md#building-a-wheel-from-its-source-archive) · [Installed version and retirement evidence](evidence.json)

## Embedded package identity and dependencies

The previous builder accepted two locally altered copies of the archive
built from the matching source. One omitted only its top-level
`PKG-INFO`. The other removed the Python version requirement from that
file. Both portable ZIPs were created even though the Python files and
`pyproject.toml` still matched.

| Source archive altered in the rehearsal | SHA-256 |
| --- | --- |
| Missing `PKG-INFO` | `0d2fffa74b714d2bdbc019ffd53f024ab7ed5bb7024543892157c9f798d347dc` |
| Omitted static Python requirement | `2c32d2bc05ae940347d6811cc5c2570b48715e763fb67969e006b6d989470950` |

The normal builder now rejects both inputs before opening a portable ZIP.
The installed Python 3.14 job uses the same checks before installing its
wheel. Each distribution requires a unique metadata file in its expected
location and a recognized metadata version. The embedded normalized name
and version must agree with the artifact identity. The wheel must retain
the source archive's static Python requirement, dependencies and extras.
Dynamic fields follow the relevant source metadata version, including the
2.6 append-only rule for declared dynamic dependencies and extras.

The valid artifacts produced an 18-member portable validation ZIP and the
two embedded Python artifacts matched their supplied bytes. The local ZIP
SHA-256 was `79b7405aaf1621e707fe881c89621e6ea0991f4ed54a04d98cfc7d943196e4c7`.
The fresh two-stage build passed the same verifier. Its wheel SHA-256 was
`8f2d7c7cbd3e37c7d915008e5f10ada5cf8fd38655691cbea51f632ae79f21fa`
and its source archive SHA-256 was
`4e1f322fa45d1596917ebf25af1ccf7fda8cf6b9242acde908fe232015201e18`.
Python 3.11, 3.13 and installed 3.14 each passed the 121-case packaging and
development workflow selection. The Python 3.13 run covered all 52 changed
executable tooling lines. [Format research](../runtime-architecture/research.md#embedded-package-metadata-and-python-abi)

The clean local suite at `af3cbbe05` passed 11,489 tests with 91 skips,
eight original-input failures and zero errors. JUnit SHA-256
`69607f89c8b2be10109e4734885fd1dfbcdfa28210605f36586469752a1c58ab`.
Hosted Windows passed 849 terminal and recovery cases, 312 Polymarket
cases and the native package smoke. Hosted installed Python 3.14 passed
126 cases with 16 optional skips. [Hosted validation](https://github.com/strmt7/simple_ai_trading/actions/runs/47065829065)

| Reviewed path | Boundary examined | Candidate Git blob |
| --- | --- | --- |
| `tools/release_metadata.py` | Archive members, embedded identity and versioned static metadata | `4f5a8dc5fad9677d68b9f3cab14d241d0314e0d1` |
| `tools/build_windows_beta_bundle.py` | Validation before portable ZIP creation | `706fde46b972276ca9891ee98be3c4379eeae647` |
| `tests/test_release_workflow.py` | Normal builder acceptance and artifact-level rejection fixtures | `bd7bbb044a64870a7815a719e4e955ba6fb68f13` |
| `.github/workflows/ci.yml` | Shared source-built distribution checks before installation | `8af2a0a562e561c0206dbc59596ef73c9e98c278` |

## Project README parity in release candidates

The portable bundle verifier now compares the declared project README,
content type and packaged UTF-8 description before producing a candidate.
The source archive also verifies the exact declared README file, including
its unique archive membership. Metadata comparison handles line-ending
normalization and the builder's final newline while preserving the README's
text. Static file and inline declarations both use the same checks.

The bundle previously accepted synthetic wheels and source archives with a
stale description, changed content type or stale or absent README file.
The focused regressions reject each case before ZIP assembly. The verified
portable package keeps the checkout's recovery and installation guidance.
[Candidate workflow](../../../release.md#verify-the-candidate) · [PyPA core metadata](../runtime-architecture/research.md#embedded-package-metadata-and-python-abi)

The release-workflow suite passed 118 cases on the project interpreter and
118 on locked Python 3.11. The exact installed Python 3.14 wheel
passed 121 package and entry point checks. The affected tests and the
malformed-input probes covered all 80 changed executable lines. Python
3.14 verified the real offline artifact pair and rejected a copy with
changed README metadata. The previous full Linux application run remains
the CPU baseline for these unchanged application sources.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Offline wheel SHA-256 | `77a81d493cc4d11f48f229a091ef5c57f104128faeff93115a4b3d022b3c9058` |
| Offline source archive SHA-256 | `c38cdaf1b10f78c52a3f812092729e91ec3f93020820fdaac0d89ba83c03a09d` |
| README verifier blob | `83766046335d1a9852d7a4506f415302f851550d` |

## Installed console entry point parity

The bundle smoke invokes both the installed Python module and the console
launcher from the candidate environment. Both run `polymarket-live --help`
from the extracted bundle and must return the same command help. The check
requires the console executable beside the managed interpreter and reports
missing or different output before the remaining runtime probes. The
bundled setup commands select Python 3.13.17, matching the hosted Windows
candidate qualification.

The release-workflow tests passed all 121 cases on both the project Python
3.13 and locked Python 3.11. The focused coverage run exercised all 11
changed executable lines. A fresh Python 3.14 installation completed the
Linux candidate smoke offline using the cached locked dependencies and
the exact wheel and source archive above. Both installed entry points
returned identical help, and SQLite 3.53.1 passed the held-reader Stop
probe. A placeholder occupied the native archive entry for this rehearsal.
The Linux run exercised the Python installation and runtime.
[Candidate procedure](../../../release.md#verify-the-candidate)

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Linux rehearsal ZIP SHA-256 | `2fd079aac71e4e678782d29d3f28f86f9afa909bd90c03cf3a8a64686883774a` |
| Bundle builder blob | `6b57fc559321af6111bf0bc4322b7dae0ed0b080` |
| Installed smoke blob | `77c173af7d0d4d81c854503795c6f35753c58473` |

## Windows beta validation evidence

The manual Windows beta previously stopped after a pytest failure without a
structured summary or coverage XML. It now retains the same outcome counts
and exact failure identity digest as Linux CI. The candidate artifact includes
the summary and its SHA-256. A failed validation uploads available reports as
`simple-ai-trading-beta-validation-evidence`. Raw test diagnostics stay in the
runner workspace. The Python test outcome and configured 75% coverage gate
still control candidate creation and publication.
[Release procedure](../../../release.md#verify-the-candidate)

GitHub applies its default `success()` check to steps without a status
function. The report steps use the completed test step's outcome and skip
cancelled runs. Report export can continue after a test failure, while the
coverage gate and candidate upload retain GitHub's default success condition.
The failure artifact uses a distinct name and two explicit file paths.
[GitHub Actions status functions](https://docs.github.com/en/actions/reference/workflows-and-actions/expressions#status-check-functions) · [Step outcomes](https://docs.github.com/en/actions/reference/workflows-and-actions/contexts#steps-context) · [Pinned artifact action](https://github.com/actions/upload-artifact/blob/cf430e030ddbb5b0abf93d22962f4752f3646cd9/action.yml)

The workflow passed actionlint 1.7.12. The 124 release-workflow and summary
cases passed on Python 3.11.18 and 3.13.5. A local command rehearsal used a
two-test fixture and generated both reports for an assertion failure, a
passing suite below the coverage threshold, and a qualifying suite. The
passing suites at 66.67% and 100% coverage returned gate statuses 2 and 0.
The validation workflow itself still needs a hosted Windows run.

| Reviewed object | Git blob |
| --- | --- |
| Manual beta workflow | `f0bdfe8f8882ebbcb548088d2fba8b6e17330d44` |
| Shared summary tool | `319f3f9c57e0a08b4035faa13a21b4bec1b0780d` |
| Workflow tests | `7a0771c30168cb62e4bdabac9bf42ff9443a760a` |

## Declared Python compatibility

A wheel and source archive with the same stale Python restriction passed the
prior metadata comparison. Both distributions now check their own
`Requires-Python` field against a static `project.requires-python` declaration
in the checkout. Equivalent clause ordering and separator spacing pass. The
comparison between the two artifacts still handles projects with dynamic
metadata. The metadata command now uses the same project table reader as the
archive checks and reports a malformed table before artifact assembly.
[PyPA project metadata](https://packaging.python.org/en/latest/specifications/pyproject-toml/#requires-python)

The release-workflow and summary suites passed 131 cases on Python 3.11 and
3.13. The focused coverage run exercised all 21 changed executable lines.
The exact offline artifacts above passed verification on installed Python
3.14. Copies with a shared `>=3.12` requirement in place of the declared range
were rejected. Pairing the original wheel with the altered source archive
also rejected the mismatch.

| Reviewed object | Git blob |
| --- | --- |
| Distribution verifier | `8bcba65cd9e8a492bac6794cf0906765751a9e5f` |
| Workflow tests | `f54ed5de32ee041470b665e6cc0cf650dbeb0720` |

## Portable base dependency verification

A hash-checked installation accepted a base requirements export that omitted
`zstandard`, even though the installed wheel declared it. The candidate smoke
now runs the same header-free, offline `uv export --locked` command during
assembly and from the extracted manifest and lock. It compares the exported
text before creating the candidate environment. After installing the wheel it
runs `uv pip check` with that same interpreter, then verifies the installed
version. Both candidates in the Windows upgrade rehearsal follow these steps.
The instructions shipped in the bundle include the installed dependency check.
[Astral environment verification](https://docs.astral.sh/uv/pip/inspection/#verifying-an-environment)

The release workflow suite passed 136 cases each on Python 3.13 and locked
Python 3.11. Diff coverage reported all six changed executable lines covered.
An offline Linux Python 3.14 run with `uv` 0.13.9 checked all 32 installed packages,
both CLI entry points and the SQLite held-reader Stop probe. The `uv` 0.13.7
used by hosted Windows produced the same export and agreed on the installed
dependency checks. Its offline installer reported an unavailable cached
dependency here. An export with `zstandard` removed failed before virtual
environment creation. Manually installing from that export reproduced the
incomplete environment, which both versions of `uv pip check` rejected.
The Linux archive used a placeholder for the native executable. Hosted and
physical Windows qualification require the actual native build.

| Verified object | SHA-256 or Git blob |
| --- | --- |
| Linux rehearsal ZIP SHA-256 | `a4e15fc6625ccfc0db670ebe2ff44a59c031960defdd718d4fa9c686315e20b5` |
| Base requirements export SHA-256 | `8f290bc19041cb1457504d97bb089857c214606a7748e2b1f0e6227bdd934d83` |
| Wheel SHA-256 | `9e6ece3babad2c85c9faad8641e9ac8e2d27e4b9e52aeaa8216594ca60d21945` |
| Source distribution SHA-256 | `3376add25244ce553b20bdc660630232951f9c243fe2ba00337c344b8ea11d68` |
| Astral source receipt SHA-256 | `070dd9292f05df0118bd687c0bd17b544e88b9c8c5f8edf27025b8509fa449e6` |
| Bundle builder blob | `8c633e791c3c08907afa4e50e3a1c235ed191f4e` |
| Installed smoke blob | `3bb5ad4568f6213b870d2d73b768a0144c206f4b` |
| Workflow tests blob | `d8b211dca24f0ae5ca6708054efcfb606e624edc` |

## Candidate tool entry points

`python -m tools.release_metadata` reads the checkout's project version.
An optional local tag inventory controls conflict checks. The command can
write a metadata JSON receipt for the build and can append workflow outputs
when the corresponding environment files are supplied.
An explicit beta label can contain a prerelease identifier such as
`2026win` or `02-win`. Purely numeric identifiers still use SemVer's
leading-zero rule. The requested label names the candidate, and the
wheel version follows the project manifest. [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html)

`python -m tools.build_windows_beta_bundle --candidate "<output>"` expects
the compiled native executable in the checkout and one wheel, one source
archive, and the locked base requirements in the output directory's
`python-dist` folder. It verifies the distributions and creates the
portable ZIP at a new path.

`python -m tools.smoke_windows_beta_bundle --candidate "<output>"` builds
the archives and exports the lock before assembly. It extracts the ZIP,
installs the bundled dependencies with their hashes, installs the wheel,
and runs the local probes. On Windows, `--baseline-source` selects a
separate compiled checkout for the upgrade rehearsal. The user controls
publication independently after candidate acceptance.
[Distribution metadata](https://packaging.python.org/en/latest/specifications/core-metadata/) · [uv lock export](https://docs.astral.sh/uv/concepts/projects/sync/)

The candidate tool docstrings identify inputs, outputs and the applicable
failure conditions. Source comparison matched the executable syntax after
excluding docstrings. The metadata command produced the expected project
identity, and both command help paths opened locally. All 141 release workflow
tests passed on source Python 3.13 and locked Python 3.11.

| Reviewed tool | Git blob |
| --- | --- |
| `release_metadata.py` | `dca2f54266390eb352b1e036cedfadc7ee7c6b28` |
| `build_windows_beta_bundle.py` | `2d2c7b14765a4a708bb2242272addcf9bbaeab63` |
| `smoke_windows_beta_bundle.py` | `7927b7d630667c63b9f1789ea94e5b2b04170a89` |

Two cases reproduced rejection of valid beta labels before the parser
correction. The source Python 3.13 and locked Python 3.11 suites each
passed 145 tests. The changed parser declaration was covered. A local
metadata invocation returned `v0.1.0-beta.2026win` as the tag value and
`0.1.0-beta.1` as the package version. The verified parser blob was
`a03bdee190a9348490115a699b4bdb18d161828f`.

The retained December 4 SemVer and uv documentation page receipts have
SHA-256 digests
`937313e8ddfccbec5b3362b9c0cfa335e97af34efa4a66ef8afdc0bed5974c0c`
and `7525459696cbcd8ffa946628b088b2c566fe397a0d38c3156926597afcf7631e`.

## Candidate output retries

The portable build reserves `python-dist` before launching the Python builder
or export. An existing archive for the requested label or an existing
distribution path stops the build before either command. Test reports can
share the output directory. On an assembly error, the build removes the
distribution directory it reserved. The ZIP writer removes an incomplete ZIP
that it created. A later smoke failure leaves the completed candidate available
for diagnosis.

Tests preserved existing archive and requirements bytes and retried the same
output after simulated Python build, requirements export and ZIP write failures.
Each retry produced a complete ZIP and preserved a pre-existing report. The
release workflow suite passed 141 cases each on Python 3.13 and locked Python
3.11. Diff coverage reported all 13 changed executable lines covered.

| Reviewed object | Git blob |
| --- | --- |
| Candidate smoke builder | `aa38a528a1a609fa74c293de74f0bc7fc785198f` |
| Workflow tests | `fa7252d0c429d57a0ccd6fcfdc44d68f8d9ea215` |

## Remove candidate installations after transient Windows locks

The hosted Windows job for `fa04eafd` reported successful installed
SQLite, held-reader Stop, native shutdown and cross-build profile
continuity probes. The outer temporary-directory removal received Win32
error 5 on a packaged Python extension. The failure skipped later
regression steps in the same job.
[Hosted Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/47428559190/job/145377940494)

The smoke retries its owned scratch and retired-installation deletions
for access-denied, sharing-violation and lock-violation errors. The six
retry delays sum to 3.15 seconds. Other errors propagate immediately.
A persistent lock still fails the smoke. The retired-directory scope
checks continue to protect the replacement installation and shared
profile before removal.

1. Inject the observed access-denied error on the first cleanup attempt
   through the normal candidate smoke. Verify the later attempt removes
   the same private directory.
2. Exercise sharing and lock violations, a persistent lock and unrelated
   filesystem errors. Verify the persistent error survives the retry
   budget and cleanup failures appear in the test outcome.
3. Run the candidate and its previous installed baseline on hosted Windows.
   Verify the complete job passes, including terminal, owned-order and
   Polymarket regressions after installation teardown. Repeat clean
   removal on the intended physical release host.

The previous implementation failed three simulated Windows smoke cases
with the injected denial. The updated local source Python 3.13 and
locked Python 3.11 scopes each passed 19 cases. All 21 changed
executable lines had coverage. These local results exercise injected
errors. The next hosted Windows candidate at `5f7cc96c` completed
portable installation and teardown, terminal regression, owned-order
recovery and Polymarket Stop checks. Physical workstation acceptance
remains open.
[Verified Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/47432780620/job/145392854571)

| Verification artifact | Digest |
| --- | --- |
| Candidate tool Git blob | `2ca233dff47cbd01e695433dca2cf320ce68d7f0` |
| Baseline JUnit SHA-256 | `b0fd57dff5c87213da8f64473422a8e8b0d91e7268063f4eed50578d8909fbaf` |
| Source JUnit SHA-256 | `1de55c4b561ccfdd955729a1ec03db078b85643f0b5f62753263ab2b1855c01e` |
| Locked Python JUnit SHA-256 | `9de6ec34dbeca93a49101c0bc10f6ba1b172d1f02fe95931de07b3919838f273` |
