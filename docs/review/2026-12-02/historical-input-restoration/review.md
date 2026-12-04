# Restore original research inputs from Git history

The last tracked `data/` tree contained 370 files across 148 study roots and
66,835,104 bytes. The exact tree is `b5701fb7f24b9d2e68c018e7f4891e1ab32ed062`
in `fbc536cfc5b7da8b20be7a6eaa21a3abd50cd07c`. Its 362 distinct Git blobs
include four empty files. All 370 file SHA-256 digests matched an independent
archive read. The original source and result bytes remain available at that
revision. [Original tree](https://github.com/strmt7/simple_ai_trading/tree/fbc536cfc5b7da8b20be7a6eaa21a3abd50cd07c/data)

The existing `uv run --no-sync python -m tools.prepare_test_history` step now
restores that exact population at the original ignored paths. It verifies the
frozen tree and checks every existing or staged file against its Git blob
before publishing the missing files. Conflicting local bytes cause a failure
and remain in place. Matching files keep their identity on repeat runs. The
separate funding sidecars retain their previous SHA-256 checks.
[Preparation tool](../../../../tools/prepare_test_history.py)

Git documents that archived paths can be omitted by `export-ignore` and that
`export-subst` can change bytes. Reconstruction checks the exact tree entries,
regular-file modes, sizes and blob identities before publishing. The isolated
proof also compared each restored file with its independent SHA-256 digest.
[Git archive attributes](https://git-scm.com/docs/git-archive#_attributes) · [Git tree entries](https://git-scm.com/docs/git-ls-tree)

The provenance audit now reads exact index paths and reports a tracked runtime
data entry even when its worktree copy is missing. One occurrence in an
archived benchmark specification limits what its original measurement could
qualify. Only the exact original path, phrase and SHA-256 are accepted. The
original document is unchanged. [Audit](../../../../tools/audit_data_provenance.py)

The empty-checkout rehearsal also tested a mismatched existing file, verified
repeated restoration and recovered two deliberately absent sandbox copies.
The focused clean checkout passed 252 tests, including the provenance audit.
Two existing missing-input tests failed, with zero setup errors.

The full isolated Linux run passed 11,327 tests with 91 skips and zero setup
errors. Eight failures matched the original missing-input cases. Two older
mocked fetch cases still expected a single checked revision. The revised tests
cover all four availability combinations for the two exact revisions. The
archival, restoration and provenance rerun passed all 21 cases with the same
tool sources. Hosted Linux then passed 11,298 tests with 98 skips, eight exact
original-input failures and zero errors. Test preparation, the provenance
audit, coverage checks, POSIX launchers and artifact upload passed. The native
Windows job also passed. [Linux job](https://github.com/strmt7/simple_ai_trading/actions/runs/46871890799/job/143428094589) · [Windows job](https://github.com/strmt7/simple_ai_trading/actions/runs/46871890799/job/143428095303)

| Record | SHA-256 |
| --- | --- |
| Independent path and file digest inventory | `b660966e2961a2c3f40eeb3131b12a0e545bb834df3b5596ba878bebcac9ab27` |
| Empty-checkout restoration proof | `35d664b4e071954341c50a3aaa8752fba40cf7e3ad8b936a0bba27e6be844dfb` |
| Retired path list with Git NUL framing | `85e1fa494151f150920545f1aaab15f480ac15d86efcf9004126b969fbb85b73` |
| Full isolated JUnit | `960213d2a4f5b79a3d28c8754d1b6da7f6fd060be5c1e01b1dd26be24a4bd4b6` |
| Focused archival JUnit | `e0e907057f5bb4c8158a719d054e866c71d07006fe14ccf9d450c07d5d03d698` |

## Partial restoration

The preparation tool verifies all existing input bytes and sends only the
missing paths to Git when repairing a partial checkout. A fresh checkout
uses the original data directory archive. Partial path selection keeps
Git's original tree attributes and falls back to the full input directory
if the Windows command line would exceed its UTF-16 limit.
[Git archive attributes](https://git-scm.com/docs/git-archive#_attributes)

A disposable checkout restored all 370 artifacts from the frozen Git tree
and then restored one deliberately removed test file. The fresh archive
was 67,266,560 bytes. The repair archive was 10,240 bytes and the other
369 timestamps matched. The restored file matched its original SHA-256.

The partial-restore regression reproduced full-directory selection on the
parent revision. The source Python 3.13 and locked Python 3.11 suites each
passed 45 tests. The scope covered all eight changed executable lines,
including a simulated Windows command-length fallback and an ignored
archive member during partial restoration.

| Reviewed record | Git blob or SHA-256 |
| --- | --- |
| Preparation tool blob | `d59df6ce688ea070dc2c1b0b05e20d214f2ada27` |
| Fresh and partial restoration receipt | `2280a867b62f6ee6409d397e7b19b93bd7858b3491636730f793ff6c3dfb09ba` |
