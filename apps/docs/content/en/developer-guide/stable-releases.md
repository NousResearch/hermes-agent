# Stable release admission and promotion

`Stable Release` is the release gate. A successful builder alone is not a
stable release. Stable releases use attempt refs as locks and final tags as
publish receipts; neither tag is a workflow trigger. Canary builds have their
own scheduled workflow.

The committed project version is always `0.0.0`. Release jobs derive the payload
version from the admitted ref and stamp isolated build trees. Do not bump version
files on `main`.

## Order

1. Refresh `origin/main` and the remote attempt and marker refs (`rc.*` and
   `abandoned-rc.*`). Derive the next SemVer from the published release family
   seeded at `0.21.5` (the last legacy CalVer release, v2026.9.24) alone: the newer of the protected R2 stable head and the
   newest published non-prerelease GitHub release with a `vX.Y.Z` tag. A
   release that builds no desktop packages moves only the second. Attempts do not move the
   version line. A cut whose next version already has a final `vX.Y.Z` tag is
   refused until that publication finishes.
2. Push an annotated `rc.<N>-vX.Y.Z` attempt ref atomically, create one
   non-prerelease GitHub draft on it, and dispatch `Stable Release` from the
   default branch with that ref as its `tag` input. The attempt number comes from the existing attempt refs of that version.
   The claim message binds its commit, attempt number, autopublish policy,
   lane set (see [Lanes](#lanes)), and
   one monotonically allocated epoch. That epoch is the release date and native
   packaging clock for every matrix leg and retry. One outstanding attempt, of
   any version, blocks a new `release`.
3. Admit the exact remote annotated tag-object SHA, its peeled commit, and that
   commit's ancestry on `origin/main`. The run itself must be the default-branch
   dispatch of `Stable Release`. Its workflows and release scripts come from
   `main`, so its Actions caches share one scope across attempts. `GITHUB_SHA` is
   `main`'s tip, never the commit under test. Every lane that tests or builds the
   payload is passed the admitted commit, and the commit-threading lint in
   `tests/ci/test_stable_release_commit_threading.py` enforces that.
4. Run the lanes the claim records: by default the whole source, Docker, Nix,
   PM bundle, install/update, Windows, signed-package, and native-upgrade
   acceptance graph, without Termux.
5. Push immutable versioned Docker and R2 artifacts from the tested bytes. The
   Docker image is pushed as soon as its own tests pass, tagged by the attempt
   ref. Do not move `stable` or `latest` aliases yet and do not rebuild for
   publication.
6. Create the annotated final `vMAJOR.MINOR.PATCH` receipt at publish, not at
   green. It binds the winning attempt's ref, object, commit, archive prefix,
   candidate-manifest SHA256 (`null` when the claim skipped bundles), Docker
   manifest digest, and autopublish policy.
7. The stable publication controller resolves releases oldest first. It creates
   `vX.Y.Z`, retargets the still-draft release onto it, strips the warning
   blocks, makes the release public as the last call, then verifies and promotes
   the receipt-bound Docker digest and advances App Installer, macOS, APT,
   downloads-page, and protected R2 heads.

A sole green draft waits unless its claim selected autopublish. A later green
claim flushes all contiguous earlier green drafts in order. An older running claim
blocks newer publication. A burned attempt is skipped, and its version is cut
again after `abandon`. Failed, cancelled, missing, and unexpectedly skipped
requirements remain red.

Docker Hub, R2, APT, GitHub, and the Store do not support one cross-service
transaction. The controller is therefore idempotent: after a partial failure,
run it again and let every mutation verify its current state before continuing.
The final tag is the custody receipt. Never rebuild or replace accepted bytes to
repair a pointer.

Promotion replaces the stable downloads page at `releases/stable/index.html` and
the unversioned stable macOS Apple Silicon installer at
`releases/darwin/stable/HermesBundled-mac-arm64.dmg` (server-side R2 `CopyObject`
from the accepted attempt archive, served with `Cache-Control: no-store` and
`Content-Disposition: attachment; filename="HermesBundled-mac-arm64.dmg"`) on
the R2 public origin, alongside `releases/darwin/stable/stable-mac.yml` and
`releases/win32/stable/stable.appinstaller`. Canary tag builds own
`releases/canary/index.html`, and a commit build owns only its claim archive's
page, `releases/tag/commit.<stamp>-v<version>/index.html`. Pages list only
staged, receipt-backed objects; an older run cannot regress a protected channel.
`scripts/releases/channel_page.py` renders both channel pages. The canary page
carries its own data as JSON, so the Linux and Hermes Light jobs, which publish
later, add their downloads to that data and rebuild the page. Both pages offer
Hermes Light first and preselected, and full Desktop second. On stable the
sequencer adds Light to the page right after promotion, once Light's own feeds
serve the release (see [Hermes Light on stable](#hermes-light-on-stable)).
Only the publication controller promotes stable. The standalone
`python -m scripts.bundles.release_artifacts promote` refuses a stable candidate
because it skips the published-release check, and
`python -m scripts.releases.channel_releases` refuses the `stable` role because
it skips the check of the candidate digest against the final release receipt.
Both would also run outside the serialized `stable-release` group. Repair a partial stable publication by
running Stable Release Publication again. A rerun repeats only an unfinished
advance (a head, candidate pointer or Docker alias still behind); it never
re-promotes a release that finished, so it never backfills the unversioned DMG
or the downloads page. Both change only with a full-desktop promotion, the page
last. `complete` leaves the page alone until the Windows App Installer feed
serves the release, so the page never links an older app. If an earlier version
of these scripts already moved the page ahead of an older advance, that
promotion leaves the newer page as it is.

## Run, publish, or abandon a stable release

Start from an exact commit already on remote `main`:

```sh
python scripts/release.py release --commit "$(git rev-parse origin/main)" --bump patch --remote origin
```

`--bump` defaults to `patch`; pass `minor` or `major` only when that change is
intentional. The selected commit must descend from the newest published
`vX.Y.Z`. With no published tag, any commit already on remote `main` is
accepted. An abandoned attempt puts no constraint on the next cut; it was often
abandoned because its commit is bad. `release` also refuses while any attempt,
of any version, is outstanding. The refusal prints the attempt's workflow run
URL, the `abandon` command, and the rerun command before it raises. In an
interactive terminal it then asks `Abandon <ref> and cut a new attempt? [y/N]`;
`y` abandons the attempt and cuts the next one, and the default is no. Anywhere
stdin or stdout is not a terminal it raises without asking.

The attempt ref is a public lock, not a SemVer prerelease. It reads
`rc.1-v0.21.5`, not `v0.21.5-rc.1`. The package version stays plain `0.21.5`.
`parse_attempt_ref` in `scripts/releases/versioning.py` is the one grammar for
the shape.

The draft body carries a fenced warning block at the top and at the bottom: do
not publish the release from the GitHub UI. Publishing it by hand skips the
`vX.Y.Z` receipt tag, the update feeds, the Docker aliases, and the Store
check. Published releases are immutable, so a hand-published release cannot
be fixed afterwards, and it blocks the pipeline: the attempt then has neither a
marker ref nor a final tag, so `release` refuses it as outstanding and
`abandon` refuses it because it is published. The publication pass strips both
fenced blocks while the release is still a draft.

Add `--autopublish` to publish immediately when the claim becomes the oldest
green release. Without it, the release stays a draft until an explicit publish
or a later green claim forces ordered resolution.

### Lanes

A stable release is a set of lanes. A build lane produces something users get;
a test lane is a suite that gates the release. `release` starts from the
default set and edits it:

```sh
# The default: everything except Termux and full Desktop on Linux
python scripts/release.py release --commit "$(git rev-parse origin/main)" --remote origin
# Only the signed Windows bundles and the Docker image, no tests
python scripts/release.py release --commit "$(git rev-parse origin/main)" --only windows,docker --remote origin
# Everything except the signed Windows pipeline (the Store bundle still builds and is submitted)
python scripts/release.py release --commit "$(git rev-parse origin/main)" --without windows --remote origin
# Only the Store bundle: no Azure signing anywhere
python scripts/release.py release --commit "$(git rev-parse origin/main)" --only windows-store --remote origin
# Everything, plus Termux, without the install/update E2E
python scripts/release.py release --commit "$(git rev-parse origin/main)" --with termux --without install-e2e --remote origin
```

`--only` replaces the default set, `--with` adds lanes and `--without`
removes them. Each takes comma-separated names and can repeat. `release --help`
lists every lane.

| Lane | Default | What it controls |
|---|---|---|
| `docker` | on | build and publish the Docker image |
| `windows` | on | signed Windows x64 and arm64 MSIX and the universal bundle, which feed the update channel |
| `windows-store` | on | the unsigned Microsoft Store bundle, submitted to Partner Center (needs no Azure signing) |
| `macos-arm64` | on | macOS Apple Silicon DMG and ZIP |
| `termux` | off | Termux (Android aarch64) APT package |
| `linux` | off | full Desktop's Linux x64 + arm64 updater feeds (non-gating; on for canaries, opt-in on stable). The AppImage builds and smokes also run for `light`, whose Linux app downloads its agent from them |
| `light` | on | Hermes Light, the default desktop download, for macOS, Windows (both signed) and Linux: builds, install/chat smoke, updater feeds and the agents it downloads. On stable a red macOS or Windows job blocks the release; Linux never gates, and nothing gates a canary |
| `ci`, `nix`, `docker-tests`, `pm-bundle`, `windows-live`, `install-e2e`, `bootstrap-version` | on | the standalone suites |
| `termux-checks` | on | Termux verification; runs only with `termux` |
| `smoke` | on | native install and chat smoke of each built desktop package |
| `upgrade` | on | signed-package upgrade acceptance (OLD to NEW) of each built desktop package |

Lanes are independent switches. A job runs only when every lane it needs is on
(`JOB_LANES` in `scripts/releases/lanes.py`), so a test lane for something that
is not built does nothing: `upgrade` with `macos-arm64` off plans no macOS
upgrade arm.

The lane set is written into the claim message (`"lanes": [...]`), never passed
as a workflow input. `admit` reads it from the claim and emits two outputs:
`lanes` (one flag per lane) and `jobs` (one run flag per lane-controlled job).
Every such job's `if` reads its own `jobs` entry, so the lane table is the only
place that says what runs. A recovery rerun cannot change it. To change a lane,
`abandon` the attempt and cut again.

The gates stay strict. `scripts.releases.stable gate` reads the lanes and
requires each job they remove to report `skipped`, and every other gated job to
report `success`. A job that ran although a lane removes it also blocks the
release. A claim cut before lanes existed (`skipBundles`, `skipTests`,
`includeMacosIntel`, `includeTermux`) reads as the lane set that gated the same
jobs. macOS Intel is no longer built, so such a claim reads only while its
`includeMacosIntel` is absent or `false`. A claim without `lanesRevision` was cut when `windows` also meant the Store
bundle, so its `windows` reads as `windows` plus `windows-store`. A claim
without `light` in its lanes, which is every stable claim cut before Light was a
stable product, builds and publishes no Light, and its gates require the Light
job to be skipped.

What a release publishes follows what it built:

- **Docker.** With `docker` off no image is built or promoted, and the final
  tag records `dockerManifestDigest: null`.
- **Bundles.** With no desktop or Termux lane there is no candidate manifest,
  and the final tag records `candidateManifestSha256: null`.
- **The desktop channel moves only for the full desktop set** (`windows` and
  `macos-arm64`). A partial set still stages its packages, records a candidate
  manifest with exactly the targets it built, and submits the Store bundle when
  `windows-store` is on. A Store-only release has no package rows, only the Store
  bundle file, and moves no channel. The protected R2 stable head, the App Installer and macOS
  feeds, the unversioned stable macOS DMG (`releases/darwin/stable/HermesBundled-mac-arm64.dmg`),
  the APT channel, downloads page (`releases/stable/index.html`),
  `releases/stable/release-candidates.json` and the signed-package baseline stay
  on the previous full release. Source checkouts of the official repository on
  `stable`, their default channel, do not stay: that channel is GitHub's latest
  published `vX.Y.Z` release (`_resolve_stable` in
  `hermes_cli/source_releases.py`) and reads no R2 pointer, so every published
  release moves them, whatever its lanes.
- **Finished.** A release that advances the desktop channel is finished when
  the protected R2 head names it. One that only moves Docker is finished when
  the `stable` alias carries the digest its final tag binds. One that moves no
  channel is finished once it is public. The sequencer uses these markers to
  decide which releases still need their publication pass.
- **No tests.** The candidate manifest records each native smoke as `skipped`,
  never as passed, and every reader that knows the claim (`complete` and the
  protected R2 advance) refuses a manifest whose smoke results disagree with the
  claim's `smoke` lane. The next full release uses that manifest as its upgrade
  baseline like any other. Cut a normal release after an untested one.

No release builds macOS Intel: the candidate manifest, the release body's
downloads table and the downloads page carry no Intel Mac row. There is one
macOS stable feed (`releases/darwin/stable/stable-mac.yml`), and `promote`
writes it from the arm64 leg alone, so Intel Macs on that feed get no
update. When Termux is left out the APT
indexes are not rewritten, so the APT channel stays on its previous release.
A release that adds a target back after one that left it out has no published
baseline for it, so that target's upgrade arm is skipped like a first release.

The claim push is the atomic version lock. Two callers may derive the same next
version, but only one push wins; the loser reports the winning tagger, time, and
commit. A rejected or abandoned claim remains spent. To publish or abandon:

```sh
python scripts/release.py publish --version 0.21.5 --remote origin
python scripts/release.py abandon --version 0.21.5 --remote origin
```

`publish` performs a synchronous supersession preflight, then dispatches the same
ordered controller used by automatic recovery. It refuses a known burned version
below a newer published release. `abandon` force-cancels the attempt's
in-progress `Stable Release` runs, deletes the draft when one exists,
writes an `abandoned-rc.<N>-vX.Y.Z` marker ref, and keeps the attempt ref. The
marker is the record of abandonment; the attempt ref is never deleted. The
version is not spent, so the next cut is `rc.<N+1>-vX.Y.Z`.

Do not manually dispatch `Stable Release` with a final tag. Recovery keeps the
original claim ref, object SHA, commit, draft database ID, autopublish policy,
and skip flags.

## Failure and recovery

When a stable run fails, its completion event starts `Stable Release
Publication`. A run that is red only because test legs failed is not a failure
to retry: it is green with auto-waived tests (below) and waits for a person.
Any other red reruns at most once, and only when it reads as an infrastructure
failure (`scripts/releases/failure_report.py` `infra`): every red that blocks
the run (not a summary gate, not an auto-waived leg or its aggregator) either
failed no step (the runner was lost), failed a setup step (`Set up job`,
checkout, `setup-pm`), or logged a network error in its first failed step
(`Failed to connect`, `Operation timed out`, `content-length mismatch`, ...).
A warning from a passing step doesn't count. GitHub reports step times to the
second, so the sequencer ignores network errors in the second shared with a
preceding step, though an `##[error]` there still counts as an earlier error.
If another step starts in the failed step's last second, the sequencer counts
lines through the first `##[error]` only if it appears in that second before
the next step's log starts. If the error appeared earlier or there's no such
marker, it ignores the shared second.

The sequencer starts attempt 2 immediately with `rerun-failed-jobs` in the
same GitHub Actions run. A real build, signing, staging or smoke red, or a second infra red,
burns the claim at once: a whole-job rerun costs 15-100 minutes and repeats a
deterministic red. A burned claim with no abandon marker is still derived from
its run, so a manual `gh run rerun <run> --failed` after a fix to CI that the
claim does not need brings it back. A lost retry request, or a crash between
publication mutations, is recovered by the next failure event or by
dispatching `Stable Release Publication` by hand.

Every source install/update E2E leg also retries itself once inside its own job
(`tests/install/e2e-assets/leg_retry.py`) when a network or service fault failed
it: the failing phase's last lines must match
`scripts/build/transient-failures.json` (the definition the desktop build's own
download retries use). Such a leg reruns all of its phases from a clean workroot,
and a leg that passes on that retry is flagged `FLAKY` in its log and step
summary. Any other failure fails at once, its log saying why it was not retried:
a retry of a deterministic red only doubles the time to it. A known failure
(`tests/install/KNOWN_FAILURES.md`) is never retried.

To rerun install/update legs against the same candidate after fixing only a test,
outside a release retry, make the same test overlay `release.py retry --test-ref`
uses and pass it as `tested-commit`:

```bash
python scripts/release.py test-overlay --commit <candidate sha> --test-ref <branch with the fix> --remote origin
gh workflow run install-e2e.yml --ref main -f commit=<candidate sha> \
  -f tested-commit=<overlay sha it printed> -f route=<leg name fragment>
```

The overlay is the candidate's tree with `tests/` (or each `--test-path`) taken
from the fix, pushed as the tag `retest-<sha12>-<k>`. `Pick release tags` refuses a
`tested-commit` whose only parent is not `commit` or that changes anything outside
`tests/`. The legs check out the overlay's test code; the product and
`HERMES_TESTED_COMMIT` stay the candidate's. A fix outside `tests/` (the matrix
generator in `scripts/sandbox/`, say) changes the product commit and needs a new
candidate.

### Auto-waived tests and the failure report

A red test leg never blocks or slows a stable release. The acceptance and final
gates list the run's jobs; a red test caller (`Full CI pipeline`, `nix`,
`pm-bundle`, `termux-checks`, `windows-live`, `Install and update E2E`,
`Bootstrap installer release identity`, `Windows signed-package acceptance`,
`macOS arm64 signed-package acceptance`) reads as passed when every red under it
is an executed test leg or an aggregator of them (`waiver.auto_waive`). Staging,
publication and the final gate then run, and the run is **green with N
auto-waived**. Builds, signing, candidate staging, Docker build and tests, the
desktop install-and-chat smokes and the summary gates stay hard gates. A red
planner or setup job a leg needs (`Install and update E2E / Expand
combinations`, `Full CI pipeline / Python tests / e2e-upgrade-plan`,
`termux-checks / Detect R2 credentials`) keeps its caller blocking: the tests
never ran. A job with job-level `continue-on-error: true` (install-e2e's
`Prepare <os> leg inputs`, which every step of keeps green anyway) is best
effort: the jobs that need it still run, so its red neither blocks nor needs a
waiver. Auto-waiving never empties a platform's update coverage
(`waiver.emptied`): when every leg of one platform's update path failed (both
`Windows signed-package acceptance` legs, or every Windows leg of `Install and
update E2E`), the caller is BLOCKING however green the rest is. A person's
`release.py waive --job ... --reason ...` passes the signed-package caller; it
refuses install-e2e, whose source gate needs a passed leg on every OS, so rerun
that platform's failed legs instead. One passing leg of
that platform frees the others to auto-waive. When no leg of an OS ran at all,
the report says `COVERAGE LOST` instead.

`All release acceptance checks pass` writes the failure report to its job
summary and as the run artifact `release-failure-report` (`failure-report.md`,
`failure-report.json`): each red job's name, URL, conclusion, first failed
step, verdict (auto-waived test leg, aggregator, manually waived, or
BLOCKING with why), whether it reads as infra, and an excerpt of its log from
the first failing assertion. Log reads are bounded (3 tries of 60 s each) and
never fail the gate.

Publishing is the human decision. `python scripts/release.py publish --version
X.Y.Z --remote origin` reads the attempt's run live, prints the same report and
refuses while any auto-waived leg is not covered by a manual waiver; read it,
then publish with `--accept-waived`. That flag reaches the sequencer as the
`accept-waived` input of `Stable Release Publication`; the sequencer never
autopublishes an attempt with auto-waived legs and never flushes one ahead of a
later green claim. The published notes END with one line per accepted test:
`Published with auto-waived test: <job> (failed in the release run; accepted at
publish)`. The report is computed from the run's latest attempt, so rerunning a
fixed test inside the same run (`gh run rerun --job <job id>`, or a
tests-only retry) updates both the report and what `--accept-waived` covers.

### Publish before the tests finish

The slowest test legs (Windows arm64 signed-package acceptance ran 38.6 minutes
after everything shipped was ready in run 48022218121) no longer hold a stable
release. `Stable release is publishable` (`publishable`, stable only) passes once
every job whose output ships passed: the builds, signing and staging, the native
smokes (`candidate-manifest`), Docker with its tests (`publish-docker`) and the
versioned bundle publish. `publish-bundles` now waits for `candidate-manifest`
instead of `acceptance`; it stages versioned files and an uncommitted Store draft,
and nothing a customer reads moves until the ordered publication pass flips the
draft. The test callers keep running and reporting, and `complete` still waits
for all of them, so autopublish only ever ships a green (or accepted auto-waived)
run. Canary and commit publication still wait for `acceptance`, so their
`--require-green` is unchanged.

While the run is still testing, `python scripts/release.py publish --version
X.Y.Z --remote origin` prints the report with every still-running test job and
every test job already red, and refuses; `--accept-pending` ships it (it also
covers `--accept-waived`). The sequencer reads a run in progress whose
publishable gate passed as green with pending tests and holds it for that
request alone. The published notes end with `Published before N test jobs
finished in the release run: ...` and any failed job's auto-waive line.
A run that has not concluded is pending even after its last test job ends:
until acceptance and the final gate decide whether a red test job is a
waivable leg, the report lists them as still running and only `--accept-pending`
ships it; `--accept-waived` alone needs a run that has finished.

The `--accept-pending` pass cannot wait in the `stable-release` concurrency
group, because the run it publishes still holds it. Every such pass shares
`stable-release-accept-pending` instead, and its reconcile job shares
`stable-heads` with every other publication pass and with the run's `complete`
job, so two passes never move heads at once. GitHub cancels an older pending job
in a group when a newer one queues; because only one `--accept-pending` pass at
a time reaches `stable-heads`, a waiting `complete` is never the one cancelled.
`release.py publish --accept-pending` also refuses while a publication pass is
queued or running.

The Store draft is uploaded before the tests finish, so `stable-store` keeps a
pending draft another outstanding claim (not published, not abandoned) owns,
and fails with the manual-upload notice instead of replacing it.

### Waive a flaky test by hand

A manual waiver is the admin record that a red is a flake; a leg it names needs
no `--accept-waived`. Record one once the run has finished. First list the
exact names of the jobs that failed in the run's latest attempt (a waiver must
quote them byte for byte; GitHub writes `->` in matrix names):

```bash
gh run view <run-id> --repo NousResearch/hermes-agent --json jobs \
  --jq '.jobs[] | select(.conclusion == "failure" or .conclusion == "timed_out" or .conclusion == "cancelled") | .name'
```

Then waive each failed test leg by that name:

```bash
python scripts/release.py waive --version 0.23.6 --remote origin \
  --job 'Install and update E2E / windows: installer-script -> hermes-update (v0.23.5 -> HEAD) / e2e' \
  --reason 'runner disk blip during npm ci; passed on rc.2'
```

`waive` refuses unless the version's outstanding attempt has a finished, red run,
and unless every `--job` is the exact name of a job that failed in that run's
latest attempt and is an executed test leg of a test caller listed above. Which
jobs under a caller are legs comes from the workflow graph of the checkout
(`scripts/releases/workflow_jobs.py`), not from their names: a leg is a real job
(not a `uses:` call) that no job in its own workflow file lists in `needs`,
except aggregators, the jobs whose `if:` holds `always()`. A job anything else
waits on is never waivable, and a job name the graph cannot place on exactly one
workflow job blocks too. An aggregator (`Install and update E2E / Source matrix
gate`, `/ Result chart`, `Full CI pipeline / All required checks pass (v2)`) is
never named, and a manual waiver excuses its red only while every other red
under the caller is a waived leg, at least one waived leg is red, and, for
`Install and update E2E`, Linux, macOS and Windows each still have a source leg
that passed. `waive` also refuses until the waiver names every failed leg of
each caller it touches. It then writes the annotated tag
`waived-rc.<N>-vX.Y.Z-<k>` on the attempt's commit, a permanent public record
naming the run, its attempt, the jobs, the reason and the GitHub login that
waived them, and runs `gh run rerun <run> --failed`.

The gates read the attempt's waivers for their own run ID. A run whose only reds
are waived or auto-waived legs concludes `failure`; the sequencer reads its
latest-attempt jobs and treats it as green when `Stable release is green`
passed, the listing shows at least one red, and every red belongs to a test
caller a manual waiver or auto-waiving clears (any other red, a summary gate
included, keeps it red). The notes end with one line per waived job:
`Published with waived test: <job> (<reason>, waived by @<login>)`. Neither
helps a build, staging or Docker red, and a code fix still needs a new attempt,
because a rerun executes the claim's code.

Two limits of the record itself. `waivedBy` is the `gh` login of whoever ran
`waive`, as that machine recorded it; the gate trusts the tag, so it is not
independent proof of who authorized the waiver. And anyone with tag push access
can push a `waived-rc.*` tag: do not rely on waivers for release approval until
the tag ruleset below covers `refs/tags/waived-rc.*`.

### Retry from a stage at current CI code

A run attempt (`gh run rerun`, the sequencer's automatic retries) reruns whole
jobs with the workflow code the run was dispatched at. To get a CI fix into a
release without cutting a new attempt, merge the fix to `main` and retry:

```bash
# Rerun only what failed (and whatever consumes a rebuilt artifact)
python scripts/release.py retry --version 1.0.2 --from failed --remote origin

# Reuse the builds and bundle, run the smokes and everything after them again
python scripts/release.py retry --version 1.0.2 --from smoke --remote origin

# A flaky test fixed on main: rerun install-e2e even though it passed
python scripts/release.py retry --version 1.0.2 --from failed --rerun install-e2e

# Fixed test code against the same release commit (see below)
python scripts/release.py retry --version 1.0.2 --from failed --test-ref main \
  --test-path tests/tools/test_flaky.py
```

`retry` (alias `resume`; `--tag canary.<stamp>-vX.Y.Z` for a canary) dispatches
a new `stable-release.yml` run on `main` for the same claim tag. It refuses
while a run of the claim is still in progress. Stages, in order: `build` (the
per-platform candidate calls and `archive-inputs`), `bundle` (Windows universal
bundle), `smoke`, `acceptance` (every test caller and the signed-package arms),
`gates`. `--from <stage>` reuses every earlier stage, which must have passed;
`--from failed` reuses every job that passed. `--reuse-run <id>` picks which
earlier run is the newest one read (default: the newest completed run). The
command prints the plan before dispatching. `scripts/releases/resume.py` holds
it.

Admission works the same way as on a first run. It resolves the claim tag to its
commit, checks the claim object, and requires the draft. Then it reads the
claim's earlier runs (newest first: a job a retry reused takes its result from
the run that really ran it, so you can chain retries) and builds the plan:

- A reused build has to have its staged handoffs
  (`releases/tag/<claim>/handoff-<name>.json`), and each one must name the claim
  and the admitted commit. Its group receipt (`darwin-arm64-receipt.json`,
  `win32-bundle-receipt.json`) is validated by `stable.validate_receipt` and
  pinned by digest for the transitions job. A build whose handoff is already
  staged can't run again: staging is immutable, so rebuilt bytes would be
  refused. Cut a new attempt to rebuild it. The handoff receipt is written
  last, so it alone marks a complete staging. A build that died partway through
  staging has no receipt and is planned to run again; its earlier part-uploads
  still collide until staging no longer leaves immutable partial files.
- A rerun build also reruns everything that consumes it (bundle, smoke,
  signed-package arm), so no smoke vouches for bytes it did not install.
- Transitions, `candidate-manifest`, Docker, the gates and publication always
  run. They are cheap and idempotent against the immutable archive.
- A diagnostic build (`candidates-linux-*`, `candidates-light`) that did not
  pass runs again instead of refusing the retry, since nothing gates on it. It
  counts as passed only if every install smoke inside it ran and passed
  (`resume.DIAGNOSTIC_SMOKES`); a canary's feed jobs then publish what it staged.
  A rebuild keeps the packages an earlier run staged (`handoff stage
  --keep-staged`) and runs the smoke again on those.

Admission turns reused jobs off in its `jobs` output and lists them in
`reused`. The acceptance and final gates, and `candidate-manifest`, read a
reused job that skipped as passed. The new run has the same run-name
(`Stable release <claim>`) and archive, and the sequencer judges a claim by its
newest run, so publication waits for the retry. That one rule covers every
decision: the claim's state, its one infrastructure rerun, its auto-waived test
legs and the failure report `publish` prints all come from the newest run's
latest attempt (`sequencer.newest_run`), never from an older run. Only runs the
default-branch controller made count (`stable.is_claim_run`: a `workflow_dispatch`
of `stable-release.yml` on `main`, or, before the controller moved on
2026-10-14, a run on the claim tag at the claim commit), so only reviewed code
can feed a release run: a lookalike dispatched from another branch never
decides a claim and is never reused by a retry. Manual waivers
name their run, so a retry starts with none. A reused job skipped in the retry,
so it is never red there and never auto-waived; the report lists it as reused.
A job auto-waived in an earlier run is not "passed", so `--from failed` runs it
again.

**Fixed test code, same release commit.** `--test-ref REF` builds an overlay
commit: the release commit's tree with `tests/` (or each `--test-path` under
it) taken from REF. Its only parent is the release commit, and it is pushed as
`retest-<claim>-<k>`. REF must be on the default branch (merged, reviewed
test code); a maintainer who reviewed an unmerged fix can pass
`--allow-unmerged-test-ref` (`retry` and `test-overlay` both take it). A hand
dispatch of `install-e2e.yml` with `commit` is refused in `Pick release tags`,
before any job runs code from that checkout or saves a cache from it, unless the
commit is on the default branch or a release or claim tag names it: only
reviewed code can feed a release run.
Admission accepts it only when it has that one parent and changes nothing
outside `tests/`. The source test callers (`ci`, `nix`,
`pm-bundle`, `termux-checks`, `windows-live`) then check out the overlay.
install-e2e and the signed-package arms get it as their separate `tested-commit`
input: every checkout in `install-e2e*.yml` takes the overlay's test code (so a
fixed `tests/install/e2e-assets` file reaches them), while their `commit`, and
`HERMES_TESTED_COMMIT` that the packaged legs compare with the packages' commit,
stay the release commit. Builds and smokes keep the release commit. The workflow YAML of
every caller always comes from `main`. The controller must be `main`
(`stable.check_controller`), because the release-signing secrets trust only the
default-branch workflow, so a CI fix has to merge before it can retry a
release.

A newly pushed claim with no observed workflow run remains unresolved for one
hour. This grace window covers the non-atomic draft and dispatch steps. After the
hour, a still-unstarted claim is derived as burned. No claim is burned during the
normal creation window.

Desktop and Termux handoffs live in the immutable R2 tag archive. The archive
key is the attempt ref: `releases/tag/rc.<N>-vX.Y.Z/`. `releases/tag/vX.Y.Z/`
is never written. Each producer writes a `handoff-<target>.json` receipt
containing the tag, commit, paths, sizes, and SHA256 digests. Per-arch receipts
live beside the candidate manifest under that prefix. Candidate assembly emits
one pinned `release-candidates.json`; consumers verify its digest and do not
re-upload the packages. Its digest is recorded nowhere before publish: the
publication pass hashes the archive copy and writes that hash into the final
tag. Docker publication pushes one immutable versioned manifest tagged by the
attempt ref and records its registry digest in the final tag. Delayed
publication promotes that digest registry-side, so it does not depend on
expiring Actions artifacts.

Windows, macOS, and Termux candidate jobs stage packages and metadata under
`releases/tag/<attempt ref>/` before acceptance. No stable feed is written at
this stage. The stable APT pool path also carries the attempt ref:
`releases/termux/stable/pool/<attempt ref>/<c>/<name>.deb`. The pool upload is
immutable with a one-year cache header, so a recut of the same version writes a
different pool key.
Immutable uploads accept an existing object only when its bytes match. If an
archive object, final-tag digest, versioned Docker tag, or read-back differs, stop
recovery rather than replacing the accepted candidate.

Candidate assembly downloads only metadata, never the multi-GB bundles. So the
Windows bundle job inspects the signed per-arch `.msixbundle` files it just
built and stages what each one embeds (its `uap13:AutoUpdate` App Installer
descriptor) as `windows-autoupdate.json` in the `windows-universal` receipt,
keyed by each bundle's SHA256. Assembly records `windowsAutoUpdate` only when
those digests are the receipt's own and both architectures point at this
release's channel feed and bundle URL; a commit claim, which feeds no channel,
records none.

The candidate manifest binds the admitted claim epoch. Admission recomputes the
stable Windows quad from that epoch and rejects a merely well-formed but incorrect
MSIX, executable VERSIONINFO, or App Installer version. Native admission also
reads the Electron artifact filename and macOS plist from the built packages. The
acceptance graph stamps an isolated bootstrap-installer tree, asks Cargo to read
the resulting Tauri package version, builds and inspects Python wheel/sdist
metadata and filenames, and checks the Nix and Docker runtime identities. Any
consumer-facing `0.0.0` or mismatched version fails the gate.

The draft stays on the attempt ref until publish. Deleting it is `abandon`, and
it does not burn the version. The annotated final tag binds the GitHub release
database ID admitted with the claim. Publish edits the release only while it is
still a draft: it creates `vX.Y.Z`, retargets the release onto it, strips the
warning blocks from the body, and reads the tag and body back. Making the
release public is the last call. Published releases are immutable, so nothing
can retarget or re-tag one afterwards.

Nothing points a client at an attempt until publish. The updater compares
versions, not URLs, and that is safe only because of this. The diagnostic page
at `releases/tag/<attempt ref>/index.html` is not an update feed, and an
attempt installed from it is not upgrade-safe: every attempt of a version has
the same package version, so the published build never replaces it. The Docker
image is pushed early under the attempt ref; the `stable` and `latest` aliases
move with the feed in the publication pass. The Store build follows the same
rule: the green run uploads it as an uncommitted draft set to auto-publish, and
only the publication pass commits it, so it goes live by itself once it passes
certification. Partner Center refuses to change a committed submission, so the
draft cannot be committed held earlier and released later. To keep a release's
Store build back for a manual release, set the repository variable
`MS_STORE_HOLD` to `true` before the publication pass: the draft is then
committed with auto-publish off, and once it is certified someone selects
Publish now in Partner Center. A submission committed held before this change
also gets that Publish now warning. A submission that
does not carry the release's Store bundle is left alone while the pass checks
older published releases for its owner. Store reconciliation runs even when
the feeds and aliases are already current, so interrupted publication can be
retried without rewinding them. A held submission records its claim in the
certification notes: a successor can replace it only after that claim has a
matching remote abandon marker. Legacy submissions without an owner record
need manual cleanup in Partner Center. A failed submission becomes a warning;
the release still publishes. Stable channel
records carry an optional `archiveRef` naming the attempt ref; `releaseTag`
stays `vX.Y.Z` and the protected prefix falls back to it when `archiveRef` is
absent.

The desktop workflow's optional `termux_upgrade_from_tag` input names an exact
published release with a Termux R2 handoff. Explicit non-publishing desktop builds
retain no downloadable job artifacts.

The desktop workflow takes a `jobs` input with the groups `darwin-arm64`,
`win32-arm64`, `win32-x64`, `win32-bundle`, `linux-x64`, `linux-arm64`, and
`termux`. Stable calls it once per group whose lane the claim selects (leaving
out `termux`, `linux`, and any other disabled lane). The `linux` lane runs
`candidates-linux-x64` and `candidates-linux-arm64` strictly outside
`candidate-manifest` and `acceptance`: on canaries `publish-linux-updater`
publishes `releases/linux/canary/canary-linux{,-arm64}.yml` one-way after
`publish-canary` when both arches stage and pass smoke; on opt-in `--with linux`
stable claims `stage-linux-evidence` records `releases/tag/<archive>/linux-evidence.json`
under the same condition, and `scripts/releases/sequencer.py` reconciles
`releases/linux/stable/` from it only after publication succeeds (a release with
no evidence receipt leaves the stable feeds unchanged). The `light` lane runs
`candidates-light` (`desktop-release-light.yml`) outside the same gates. Its
files share the canary's archive with full Desktop, which writes the same feed
and metadata names there, so `scripts/releases/light.py` stages Light's under a
`light-` prefix. After `publish-canary`, `publish-light` moves
`releases/{darwin,win32,linux}/light/canary/` one platform at a time, each only
if its packages staged and passed an install smoke against a real gateway, and
adds Hermes Light to the canary downloads page. The Mac arch and the Windows bundle
stage a receipt, and each install arm starts from its own receipt as soon as
its own bytes are staged. `acceptance` is the one join that blocks publication.

On canary and stable tags each native build also stages its payload alone as
`HermesAgent-<version>-<platform>-<arch>.tar.zst` (`scripts/releases/local_agent.py`),
packed from the signed `.app` on macOS and the signed `.msix` on Windows, and reads
it back to check that it holds the same files. Once the release is admitted,
`local_agent.publish` writes `releases/tag/<tag>/hermes-agent-<platform>-<arch>.json`,
and Hermes Light downloads the agent from there. On stable the archive stays under
the attempt that built it. A failure in either step only warns.
`apps/desktop/electron/local-agent/real-agent.test.ts` runs the whole life of such an
agent on macOS, Windows or Linux, given a built payload.

### Hermes Light on stable

Light is the default desktop download, so a stable release treats it like full
Desktop:

- **It gates.** `publishable` requires `candidates-light`. Its macOS and Windows
  builds, bundle assembly and install smokes are not `continue-on-error` on a
  stable claim, so one red job blocks the release, and no waiver clears it. Light's Linux jobs keep
  `continue-on-error`, as full Desktop's do, so a red AppImage never blocks.
  `--without light` cuts a release with no Light at all: installed Lights stay on
  the previous release and the downloads page offers only full Desktop.
- **Nothing live moves in that run.** It stages packages under
  `releases/tag/<archive>/`. `stage-light-evidence` records
  `light-linux-evidence.json` there when both AppImages staged and passed.
- **The sequencer publishes it.** After the release is public and every other
  channel is done, `light.publish_stable` publishes the agents Light downloads,
  then moves `releases/darwin/light/stable/stable-mac.yml` and the unversioned
  `HermesLight-mac-arm64.dmg` beside it,
  `releases/win32/light/stable/stable.appinstaller`, and, only with the evidence
  receipt, `releases/linux/light/stable/stable-linux{,-arm64}.yml`. Then it adds
  every platform whose feed serves the release to the downloads page. Each pass
  repeats this for the newest public release that has the lane: a finished one
  writes nothing, and no feed moves to an older release.
- **A failure is visible.** A macOS or Windows feed left behind fails the
  sequencer pass after all its other work; the next pass retries it. Linux only
  warns.

The Microsoft Store package stays full Desktop. A Store listing has one package
identity, so submitting Light there would turn every existing Store user's
install into Light on their next update.

Every gate and every candidate starts straight after `admit`. CI is a gate that
`acceptance` requires, not a lock the signed builds wait behind, so a slow gate
cannot delay a bundle; the price is that a broken `main` still pays for signed
candidates that `acceptance` then refuses.
The `smoke-win32-universal` job is gone; the per-arch MSIX smokes cover each
arch, and the Windows install arms install the `.msixbundle` on both arches.
Stable runs those two MSIX smokes in its `win32-bundle` call, beside assembly,
not in the per-arch calls: assembly starts as soon as both arches are built
instead of waiting for the slower arch's smoke, and the bundle call (so
`candidate-manifest`) still fails when either smoke fails.

## CDN cache purge

The public download origin is CDN77 in front of the R2 bucket, so an object a
release overwrites (feeds, channel heads and aliases, downloads pages, APT
indexes) stays stale at the edge until it is purged. `purge-cdn` in
`stable-release.yml` runs last on stable and canary runs, after `complete`, the
publish jobs and the Linux feed and evidence jobs. It runs
`python -m scripts.releases.cdn77 purge --since <run created_at>`, which lists
`releases/` in R2 and purges the URL path of every object modified since the
run was created, except objects `r2.cache_control_for` marks immutable or
private. R2's own `LastModified` decides what changed, so the purge needs no
per-job bookkeeping, covers copies and sequencer writes, and a rerun of failed
jobs still purges what an earlier attempt wrote (`created_at` belongs to the
run, not the attempt). A run that published nothing purges nothing. The
reconciler (`stable-release-publication.yml`) runs the same purge after its
own sequencer pass.

Configuration: secret `CDN77_API_TOKEN` (in the `release-signing` environment)
and repository variable `CDN77_CDN_ID` (the CDN Resource id). With either unset
the command logs a warning and exits 0. The job and the reconciler step are
`continue-on-error`: the sequencer reads a Stable Release run's conclusion, and
the bytes in R2 are already correct, so a CDN77 outage must not turn a
published release red. The purge step is `continue-on-error` as well, because
the waived-release check and the canary red tracker read each job's conclusion:
a failed purge shows as a failed step inside a green job.
Purges are batched at CDN77's 2000 paths per request (20 requests per 5
minutes per account).

## Tag namespaces and receipts

Before relying on attempt refs as locks, apply a repository ruleset for
`refs/tags/v*`, `refs/tags/rc.*`, `refs/tags/abandoned-rc.*` and
`refs/tags/waived-rc.*` that restricts
creation to organization administrators and the release integration and blocks
update and deletion. The ruleset is not applied yet; until an admin applies it,
these locks are honor-system — anyone with push access can delete a marker ref
or move a receipt tag. Attempt refs, marker refs, and final tags are immutable.
Channel builds write annotated post-build receipts such as
`v0.0.7+channel.<YYYYMMDDTHHMMSSZ>.<run-id>` only after publication succeeds.
Receipt tags do not create GitHub releases and do not trigger workflows. A
commit build writes no receipt: its claim tag, made before the build, is its
identity (see below).

A canary tag is `canary.<YYYYMMDDTHHMMSSZ>-v<stable>`, the same claim shape as
a stable `rc.N-v<stable>`, so nothing that lists `v*` release tags mistakes it for
a release. The tag is the canary's identity everywhere: its GitHub prerelease,
its archive (`releases/tag/<tag>/`), the tag stamped into its builds and its
Docker image tag. The version it publishes is `<stable>+canary.<stamp>`. Build
metadata intentionally makes it SemVer-equal to its stable core; the protected
channel record and embedded UTC timestamp decide progression. Desktop clients
treat that validated channel sequence as the update authority rather than
asking SemVer to order build metadata.

A canary runs the Stable Release pipeline itself. Its tag message is its claim:
the lanes it runs (`release.py --canary` takes `--only`, `--with` and
`--without`, starting from every lane except the signed-package upgrade arms,
which a canary can never run) and whether a red suite holds its publication
(`--require-green`, the default, or `--no-require-green`). `Canary Release`
runs once a day at 06:41 UTC from the default branch with `--no-require-green`.
Publication still waits for the selected suites to finish. The candidate must
build and pass its smoke tests, but unrelated suite failures do not block it.
A manual dispatch starts one at any time and requires every selected suite to
pass unless its `require_green` input is off. Runs queue with
`cancel-in-progress: false`. If `main` still points at the last Canary commit,
the nightly rebuilds it when Stable has a newer version. Otherwise it resumes
an unpublished claim or skips an already published build.

After the sequencer verifies a stable advance, either publication workflow
requests one Canary catch-up with the nightly build and smoke policy.
If verification failed after the channels moved, a successful recovery requests
the same check even when there's nothing left to publish. The check waits
for any running Canary build, then compares the published stable version with
the stable core of the live Canary. If Stable is ahead, the catch-up run
tags whichever published commit contains the other. That can mean
rebuilding the same Canary commit with a new version. It never takes extra
commits from `main`, and refuses divergent histories or a target outside `main`.
The result uses the Canary package identity and feeds, so existing installs
keep receiving nightlies. The stable release does not wait for the rebuild.
To preview the decision without creating a tag, run
`python scripts/release.py --canary --catch-up --remote origin` in a full checkout
with current tags and `origin/main`.

The retired `v<stable>+canary.<stamp>` and
`-canary.` identities are no longer produced; old ones age out through
`--prune-canaries`.
If a process stops after pushing the canary tag, rerunning the command verifies
the exact remote tag object, repairs the missing draft, and redispatches until the
protected canary head receipts that tag.
The protected publication controller verifies that exact annotated tag object
before it flips the GitHub prerelease from draft to public, reads both states back,
and only then advances the R2 head.
Only Stable Release's `publish-canary` job publishes a canary. A direct dispatch of
`desktop-bundled-release.yml` refuses a release tag, and the controller refuses
any other workflow as a canary publisher. The canary Docker aliases (`:canary`,
`:canary-desktop`) move only after `publish-canary` succeeds, so they follow the
claim's green policy and lanes like every other canary channel. The canary's
Termux packages go to `hermes-canary` under a pool prefix named by its tag, just
as a stable attempt's go to `hermes-stable` under its attempt ref.

Pull requests and pushes to `main` run no E2E suite. Each daily `Canary Release`
dispatches `Stable Release` with the canary claim tag, running full CI with
`release: true`, install/update E2E, and Windows live E2E directly inside the
canary pipeline so an E2E regression shows up within a day of landing rather than
at the next stable claim. Scheduled runs pass `--no-require-green` so a red suite
reports without blocking canary publication once the candidate builds and smokes
pass, and `stable-release.yml`'s `track-canary-red` job keeps one
`install-e2e-red` issue open while the latest canary run is red (`install-e2e-red.yml`
remains available for manual dry-run preview/replay). The `notify-canary-discord`
job posts one ✅ or ❌ line per finished canary to the project's Discord.

## Canary and one-off desktop identities

`release.py --canary` builds the separate canary application. Its package
identity and CLI command (`hermes-canary`) differ from stable; the existing
canary feed updates that application only. One-off builds use
`release.py --build-commit REV --remote REMOTE` (add `--publish` to dispatch).
Their application identity and CLI command (`hermes-<7-character-sha>`) include
the pinned commit. Two different commit builds do not replace each other.
A commit build runs the Stable Release pipeline itself (see
[Commit builds](#commit-builds)).

Branding is selected from those build inputs, not from runtime settings:
canary uses yellow/dark-yellow icons; one-off builds use red icons bearing
the short SHA. All desktop icon formats derive from the same artwork.

One-off stamps use `source: commit-build`. No app update feed or App Installer
subscription is published for them, and both the GUI and bundled CLI refuse
update requests. They direct the recipient to ask the developer for a new
build. Source checkouts are separate: an official-repository checkout follows
`stable` and a fork or mirror follows `main`, until
`hermes update --set-channel` picks another channel.

### Commit builds

`release.py --build-commit REV --remote REMOTE` claims an exact pushed commit
with an annotated tag `commit.<YYYYMMDDTHHMMSSZ>-v<version>` (the pyproject
version at REV) and dispatches `stable-release.yml` on it from the default
branch, using the same claim/admission pipeline as stable and canary releases.
Without `--publish` it prints the claim, its lanes and the dispatch command and
creates nothing. The claim message records the lanes, the green policy and the
bundle defaults; admission reads only the claim, and `stable verify` refuses
any candidate leg whose bundle environment differs from it. Stable Release runs
only from `main`, so a repository whose default branch is another one gets no
claim: `--build-commit` dispatches the tagless `desktop-bundled-release.yml`
commit build on that branch instead (its page is
`releases/commit/<sha>/index.html`), and refuses `--only`, `--with` and
`--without` there.

Because a commit build runs arbitrary pushed commits rather than reviewed
release commits, it enforces four trust-boundary rules:

- **Bundles + smoke only:** it starts from `windows`, `macos-arm64` and `smoke`;
  `--with termux` adds the Termux `.deb` build, `--with light` adds signed Hermes
  Light for macOS and Windows, and `--only` / `--without` narrow that set. Shared-cache workflows and release-only lanes (`ci`,
  `docker`, `docker-tests`, `nix`, `pm-bundle`, `install-e2e`, `termux-checks`,
  `windows-live`, `upgrade`, `windows-store`, `linux`, `bootstrap-version`) are
  refused.
- **Read-only caches and no APT signing key:** every native build leg
  (Windows, macOS and Termux, and Light's) runs with `cache-mode: read` and skips
  every cache-save step. No build leg of a commit claim gets an R2 secret: a fresh
  runner with only the controller's code checks, records and stages the packages. The commit Termux leg has no access to
  `TERMUX_APT_GPG_KEY` or `TERMUX_APT_GPG_PASSPHRASE` and stages only the
  downloadable `.deb` (never an APT repository).
- **Identity & pre-PR compatibility:** its packages are versioned like a
  canary's (`X.Y.Z+commit.<stamp>`, the stamped Windows quad, Debian
  `X.Y.Z~commit.<stamp>-1`) while keeping the `Commit<sha7>` application
  identity and `source: commit-build`, so every updater refuses them. A commit
  whose tree doesn't declare a claim build in
  `scripts/releases/commit_claim_build.txt` (every commit predating commit-claim
  packaging) still builds cleanly through the tagless `--commit` path while the
  default-branch controller records, smokes and stages it under the claim
  archive; a declared contract the controller doesn't know is refused.
- **Publication:** none. Its only publication job, `publish-commit`, renders
  the accepted candidate's full downloadable assets (`.msixbundle`, per-arch
  `.msix`, macOS `.dmg` and `.zip`, Termux `.deb`, and Hermes Light's when its
  jobs all passed) at
  `releases/tag/commit.<stamp>-v<version>/index.html` and in the run summary
  (waiting for every selected check with `--require-green`, the default, or
  only for the built candidate with `--no-require-green`). Channel and feed
  writers, APT staging, Docker push and Store submission all refuse commit
  claims.

The page links its source commit and lists the explicit non-secret
`--bundle-env` defaults and `--bundle-unset` clears baked into the desktop
bundles (not the CI environment), as JSON strings with clears labeled
**Unset**; the section is omitted when there were none. `--build-commit`
prints the page URL before dispatch, including in dry runs;
`CLOUDFLARE_R2_PUBLIC_URL` overrides the public origin. Each commit build runs
in its own concurrency group, so it never queues behind a release, and both the
stable publication reconciler and sandbox image workflow ignore it.

Commit builds keep 90 days: the daily canary workflow's prune deletes claim
archives and claim tags older than that (and lets legacy
`releases/commit/<sha>/` pages from tagless builds age out on the same window).

Tagged builds also publish a per-tag diagnostic page at
`releases/tag/<tag>/index.html` after build or feed failures, including when no
artifacts were uploaded. An incomplete build does not advance the channel page
or pass the release-success gate.

Store submission retains its fixed official stable identity. Nonstable
packages must not be submitted under that identity.

## Dynamic channels in R2

Channel names are R2 objects, not a repository registry. A preview channel owns
one native application identity across exact-commit builds. The immutable build
request records its source commit, bundle defaults, channel sequence and package
versions separately. The existing native build and smoke jobs must all pass
before the channel head advances.

Preview a custom build, then explicitly dispatch it. Repository identity does
not select behavior: the same direct dispatch runs from any GitHub remote, but
`--channel` performs no R2 access locally — it resolves the exact pushed commit
and dispatches the default-branch workflow, whose privileged allocation step
creates the channel and mints the immutable build request in CI. The local
command needs only a `gh` token with write, maintain or admin permission on the
selected repository; no R2 credentials are required.

```sh
python scripts/release.py --channel pm-preview --build-commit my-branch --remote origin
python scripts/release.py --channel pm-preview --build-commit my-branch --remote origin --publish
python scripts/release.py --channels --remote origin
```

By default a preview channel installs as its own side-by-side app (`Hermes
NAME`, its own package ID). To test an exact commit as the regular app instead,
create the channel with `--branding stable`: it copies the published stable
channel's name, icon and package ID, so the build installs over the official
app, shares its desktop settings, and later updates follow the channel. Branding is fixed when the channel is
created; repeat the flag on every dispatch of that channel and use a new channel
name to change it. `--branding` needs `--channel`, since a plain one-off commit
build always carries its `Hermes Agent <sha>` identity.

```sh
python scripts/release.py --channel my-commit --branding stable --build-commit SHA --remote origin --publish
```

Disposable R2 scoping is opt-in, for test runs only. Dispatch the desktop
workflow with `disposable_channel` and `build_commit` to allocate a namespace
under `ci-disposable/<repository-id>/<run-id>/`, then use the exact scoped build
command from its summary. For local administration of that allocation, carry
its `R2_DISPOSABLE_RUN` and `GITHUB_REPOSITORY_ID` in the command environment,
with the configured public URL still at the unscoped root. These are test-run
inputs, not persistent application settings; the repository ID is checked
against the selected remote before credentials are read, so a scoped namespace
still belongs to exactly one repository.

The first publishing invocation creates the channel (during CI allocation), and
later invocations retain its identity. Requests and artifacts live under
`releases/channel-builds/BUILD_ID/`; the mutable pointer is
`releases/channels/NAME.json`. A failed build leaves its previous head intact.
Conditional writes reject stale publication and permanently retired channels.
Retrying re-dispatches `--channel NAME --build-commit SHA --publish`, which
allocates a fresh sequence slot in CI; there is no separate resume command.

Retirement pins the current official stable build as the first receiver:

```text
python scripts/release.py --retire-channel pm-preview --to stable --minimum-version VERSION --remote origin
```

Add `--publish` only after reviewing the dry run and the exact native acceptance
evidence. This does not rebuild stable under the preview identity or silently
uninstall clients. Protocol-aware clients offer a consented cross-application
handoff; the destination must confirm readiness before preview removal. Keep
the retirement object and pinned artifacts available for offline clients.
Existing one-off builds have no retirement reader and require replacement.

The destination manifest must declare receiver support read from its packaged
stamp. The existing protected release workflow owns acceptance; there is no
separate public certification document or dependency on expiring Actions artifacts.
Native signature and identity checks, recipient consent, preserved-state preflight,
and destination readiness remain mandatory. An offline preview reaches its pinned
first receiver even after stable advances; that app then updates through stable.

Before shipping R2-only source readers, seed the existing `main` source-branch
record and published stable/canary records through the explicit protected
bootstrap operation. Review actual accepted manifests; do not invent a native
manifest for `main`. Production seeding, CDN cache/CAS verification and native
signed-package qualification are release operations, not implied by a passing
local helper suite. Never store the bootstrap output as a repo channel list.

## Signed-package baseline

The last successful stable release that shipped bundles records
`releases/stable/release-candidates.json` on the configured R2 public origin.
A release that skipped bundles does not replace it.
When no baseline exists, the release still runs every native smoke but skips
the signed-package upgrade arms. A `baseline-manifest` input that does not
exist is a blocker.
It identifies actual Windows universal MSIX bundles, macOS ZIPs and package
provenance. The next run combines those records with its candidate manifest
and uses the existing native bundled-update drivers.

For an existing stable release that predates this metadata, supply
`baseline-manifest` as an HTTPS URL on the configured R2 public origin to a
current schema-2 manifest of its actual published packages and successful native
smoke results. Schema-1 candidates are rejected; there is no legacy admission
path. Manifest redirects must stay on the same origin. The baseline tag must be
a published stable release, package identities must agree, and versions must
increase. Stable Windows
packages use electron-builder's `storePackageVersionAt` policy over the admitted
claim tag object's immutable tagger timestamp (`year.hourOfYear.secondOfHour.0`),
independently of the SemVer payload tag.
Missing baseline
artifacts are a blocker, not permission to fabricate or skip acceptance.
See [the bundled update contract](https://github.com/NousResearch/hermes-agent/blob/main/tests/install/BUNDLED_UPDATES.md).

## Explicit exclusions and policy

- Desktop core E2E (`e2e-desktop-core.yml`) and Desktop update E2E
  (`e2e-desktop-update.yml`) are required on release runs.
- Install/update E2E and native signed-package acceptance are **not** deferred.
  Only a claim without the `install-e2e`, `smoke` or `upgrade` lane removes
  them, and the gate then requires them to be skipped.
- PR-only history, label and diff review checks do not apply to a stable tag.
  All applicable source CI jobs still run, regardless of changed paths.
- OSV vulnerability findings retain their existing advisory policy. Required
  scanner execution failures are failures, not advisory findings.
- Linux desktop AppImages, full Desktop's and Hermes Light's, are diagnostic and
  non-gating on canary and stable. Hermes Light for macOS and Windows gates a
  stable release and never a canary.
  Native Linux PM bundles, Docker, Nix and install/update checks remain required.
- Housekeeping, autofix, comment and skills-index/deploy workflows are not
  release acceptance suites.

## Implementation ownership

Actions owns job ordering, runner selection, permissions and environments.
Python owns shared release admission, manifests, artifact hashes, publication
and channel promotion under `scripts/releases/` and `scripts/bundles/`.
Electron-builder configuration/hooks and native Windows/macOS adapters remain
in JavaScript or PowerShell. These adapters consume release facts rather than
reimplementing the release gate. Gate jobs use only Python's standard library;
they do not install the application or the JS workspace to report a verdict.

`scripts.bundles.release_artifacts` owns App Installer XML and feed publication.
Its serializer takes explicit package identity, publisher, version, subscription
URI and artifact URI. Stable promotion uses the accepted candidate metadata;
canary publication verifies the native bundle manifest against the adapter's
expected identity before uploading the bundle, then the descriptor. Native SDK
bundling/signing stays in `stage-msixbundle.mjs`. Store and commit builds stop
before that feed handoff; `stable-store` submits the verified candidate without
rebuilding it. Native acceptance uses the same Python serializer, including its
12-hour on-launch check policy.

Signing and publication credentials stay in their protected job environments.
The source CI call does not inherit deployment secrets. Configure the existing
release-signing and container-publish environments before running this pipeline.
