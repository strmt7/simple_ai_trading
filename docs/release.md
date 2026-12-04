# Windows beta candidate workflow

Start with the candidate-only mode of the manual `beta-release` workflow.
It builds the native Win32 application and both Python distributions on the
selected revision, then uploads a verified candidate for review. The
`publish_release` input defaults to `false`.
[Workflow definition](../.github/workflows/release.yml)

## Verify the candidate

1. Select the intended `main` commit. Leave `release_version` empty to derive
   the beta label from `pyproject.toml`. The current package version is
   `0.1.0b1`, which maps to the GitHub tag `v0.1.0-beta.1`.
2. Leave `publish_release` and `replace_existing` disabled. The Windows job
   runs the package tests and coverage gate, builds the native executable,
   checks both Python distributions and exercises the portable launcher.
   The smoke re-exports the base requirements offline from the extracted lock
   before installation. It runs `uv pip check` against the new environment after
   installing the wheel. Repeat the dependency check before launching on Windows.
   [Dependency verification](review/2026-12-02/release-distribution-identity/source-parity.md#portable-base-dependency-verification)
   The installed module and console script must produce identical command
   help. Use the exact managed Python version shown in the bundled notes
   when repeating installation on the physical Windows host.
   The bundle check compares the README declared in `pyproject.toml` with
   the descriptions in the wheel and source metadata. When the declaration
   names a file, the source archive also carries those exact README bytes.
   [README verification](review/2026-12-02/release-distribution-identity/source-parity.md#project-readme-parity-in-release-candidates)
   Both archives must also carry the Python compatibility range declared in
   `pyproject.toml`. [Python compatibility verification](review/2026-12-02/release-distribution-identity/source-parity.md#declared-python-compatibility)
3. Retrieve `simple-ai-trading-beta-release-candidate` from the exact successful
   workflow run. Record the commit, run, metadata, test summary, coverage
   and SHA-256 files. Verify each checksummed artifact against its adjacent
   file. When validation fails, look for
   `simple-ai-trading-beta-validation-evidence`. It holds the available
   structured test summary and coverage report. Refer to the exact run logs
   for setup failures that occurred before either report could be generated.
4. Exercise the approved candidate on a supported physical Windows host. Check
   installation, launcher and command parity, original profile selection,
   Stop and recovery. Preserve evidence from any incomplete qualification.
   [Release acceptance](RELEASE_IMPLEMENTATION_GUIDE.md)

For a local candidate smoke, choose a new `--candidate` directory when a
portable ZIP with the same label or a `python-dist` directory already exists.
The build may share an output directory with test reports. A failed assembly
cleans up the distributions created by that attempt so the same directory can
be retried. Retain a completed bundle if its later smoke fails.

The test summary records outcome counts and an exact failure identity digest
using the same format as Linux CI. Raw JUnit output stays in the runner
workspace. A failed test or coverage gate blocks candidate creation and
prerelease publication.
[Failure evidence](review/2026-12-02/release-distribution-identity/source-parity.md#windows-beta-validation-evidence)

## Publish an approved beta

Publication uses a separate job after the Windows candidate passes. The release
owner enables `publish_release` for the approved revision. The publisher reads
the verified candidate, checks its metadata and attaches the portable package
and checksum files to a GitHub prerelease.

Replacing an existing beta requires `replace_existing=true`, an exact
`release_version` and the acknowledgement `replace <existing-beta-semver>`.
The publisher checks those values before replacing existing release state.
[Publication code](../tools/publish_windows_beta.py) · [Release metadata](../tools/release_metadata.py)
