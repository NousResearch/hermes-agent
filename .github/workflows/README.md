# GitHub Actions workflows

This directory has 47 workflow files. Most of them are **reusable workflows**
(`on: workflow_call`). They never start on their own; an entry-point workflow
calls them. This README covers what starts each workflow, which jobs it skips
and why, how to run it by hand, and how a regular CI run differs from a
release run.

The YAML is the source of truth. If this file and a workflow disagree, the
workflow wins. Fix this file in the same PR.

- [Map](#map)
- [Things to know first](#things-to-know-first)
- [Regular CI: `ci.yaml`](#regular-ci-ciyaml)
- [Standalone PR / main checks](#standalone-pr--main-checks)
- [PR helpers](#pr-helpers)
- [Post-merge automation on `main`](#post-merge-automation-on-main)
- [Scheduled monitors](#scheduled-monitors)
- [Releases](#releases)
- [Manual-only and iteration-branch workflows](#manual-only-and-iteration-branch-workflows)
- [Full index](#full-index)
- [Known dormant or inert paths](#known-dormant-or-inert-paths)

---

## Map

```
pull_request / push main
 ├─ ci.yaml  (CI)  ── detect ──┬─ tests.yml ─────────────── (e2e jobs: release/dispatch only)
 │                             ├─ tests-os.yml ──────────── windows-install-update-e2e.yml
 │                             ├─ lint.yml, js-tests.yml, rust-tests.yml, catalog-tests.yml, plugin-catalog-ci.yml,
 │                             │  agent-catalog-ci.yml
 │                             ├─ remote-backends.yml, bootstrap-installer.yml, docs-site-checks.yml
 │                             ├─ e2e-desktop-core.yml (full: release/dispatch; deflake: PRs touching core specs)
 │                             ├─ e2e-desktop-update.yml (release/dispatch only)
 │                             ├─ desktop-perf.yml (release/dispatch only; advisory, not in all-checks-pass)
 │                             ├─ repo-guards.yml (one job: every cheap guard as a lane-gated step)
 │                             └─ all-checks-pass  ← the ONLY required branch-protection check
 │                                                   (+ the CI timing report steps)
 ├─ docker.yml   (own run; build/test, push :main on main)
 ├─ nix.yml      (own run; nix flake check)
 └─ path-filtered: pm-bundle, termux-verify, sandbox-image, windows-bundle-sdk,
                    codeql-canaries

workflow_run CI started  → ci-review-comment.yml (live PR comment)
PR labeled run-e2e       → label-rerun.yml (reruns CI, Docker, Nix)
PR comment /preview      → docker-preview.yml (a member's request: build and publish a preview image)

schedule daily 06:41 UTC → canary-release.yml → (release.py dispatches) stable-release.yml
                                                 ├─ track-canary-red job → one `install-e2e-red` tracker issue
                                                 └─ notify-canary-discord job → one status line in Discord

release.py release       → stable-release.yml ─┬─ ci.yaml (release: true, strict gate)
 (pushes rc.N-vX.Y.Z,                          ├─ docker.yml (release-phase test → publish)
  dispatches on main)                          ├─ nix.yml, pm-bundle.yml, termux-verify.yml
                                               ├─ windows-venv-e2e.yml, install-e2e.yml
                                               ├─ desktop-bundled-release.yml (candidate / publish)
                                               └─ install-e2e-{windows,macos}-run.yml (signed upgrade)
Stable Release completed (failed) → stable-release-publication.yml (rerun failed jobs / publish)
Verified stable advance (either publisher) → canary-release.yml (catch_up=true)
```

---

## Things to know first

### Entry points vs reusable workflows

| Kind | What starts it | Files |
|---|---|---|
| Entry point | `pull_request`, `push`, `schedule`, `workflow_run`, `workflow_dispatch`, `release` | `ci.yaml`, `docker.yml`, `nix.yml`, `canary-release.yml`, `stable-release.yml`, and the others under the headings below |
| Reusable only | Another workflow's `uses: ./.github/workflows/<file>` | Most `ci.yaml` children (`tests.yml`, `lint.yml`, …), `desktop-bundle-smoke.yml` (also dispatchable), `install-e2e-run.yml`, `install-e2e-{windows,macos}-run.yml` |
| Both | Its own triggers **and** a caller | `nix.yml`, `docker.yml`, `pm-bundle.yml`, `termux-verify.yml`, `windows-venv-e2e.yml`, `windows-install-update-e2e.yml`, `install-e2e.yml`, `desktop-bundled-release.yml`, `ci.yaml`, `archive-inputs.yml` |

A reusable workflow does not show up as its own run in the Actions tab. Its
jobs appear inside the caller's run, under the caller's job name (for example
`Python tests / Run tests (1/6)`).

### The `commit` input

Almost every reusable workflow takes `commit` ("Commit to test and build.
Empty keeps the triggering commit."). Regular CI leaves it empty, so it tests
`github.sha`. A stable release dispatches on `main`, so `github.sha` is
`main`'s tip there, not the commit under test. `stable-release.yml` therefore
passes the admitted claim commit down through `commit` (or `ref` for
`pm-bundle.yml`). `tests/ci/test_stable_release_commit_threading.py` enforces
this.

### Concurrency (what cancels what)

The pattern repeats across files:

- **Pull requests:** one run per PR per workflow. A new push cancels the older
  run (`cancel-in-progress: true` for `pull_request`).
- **Dispatches on a side branch** (`refs/heads/*` other than `main`): keyed on
  `github.ref`; in `ci.yaml` a newer dispatch on the same branch cancels the
  older run, so a re-dispatch never queues behind a stale one.
- **Pushes to `main`, dispatches on `main` or a tag:** keyed on `github.ref`.
  `ci.yaml` does not set `cancel-in-progress` for them (GitHub may still
  replace a *pending* run in the group). Some children (`tests.yml`,
  `lint.yml`, …) still use `cancel-in-progress` for non-tag refs.
- **Release / `commit`-pinned calls:** keyed on `github.run_id`, never
  cancelled. A parent rerun cannot kill a child that is still running.
- **Release controllers:** `canary-release`, `stable-release`
  (shared with `stable-release-publication`), `pages` (deploy),
  `docs-search-monitor`, `install-e2e-red-tracker`. All of them queue
  (`cancel-in-progress: false`).
  GitHub keeps only one *pending* run per group unless the workflow sets
  `queue: max`, as `canary-release` does. `install-e2e-red-tracker-auto` serializes
  automatic canary tracking (`stable-release.yml`'s `track-canary-red` job)
  together with live manual replays (`install-e2e-red.yml`, `dry-run=false`)
  so both cannot open a duplicate issue; dry-run previews get a group of
  their own.

### "Skipped" is not "failed"

A job whose `if:` is false reports **skipped**, and no runner starts. In
regular CI, `all-checks-pass` treats a skipped job as fine when `detect`
did not select it. In release mode a skipped required job **fails** the gate
(see [Release mode](#release-mode-inputsrelease--true)).

### Forks and secrets

- `ci.yaml` runs PR-controlled code. It never gets `secrets: inherit` or
  GitHub App credentials. Do not add them.
- Jobs that need secrets either run only on `main` pushes or dispatches
  (`docker.yml` publish, `archive-inputs.yml`, `deploy-site.yml`) or check the
  repo (`github.repository == 'NousResearch/hermes-agent'`). On a fork they
  skip.
- Jobs that need R2 read the secret into job `env` and skip their steps when
  it is empty (a job-level `if:` cannot read `secrets`). This applies to
  `archive-inputs`, the `canary-release` R2 prune, `deploy-site` →
  `publish-catalog-feeds`, and
  `termux-verify` → `r2-provisioned`. An unprovisioned fork or environment
  stays green and does not go red. `purge-cdn` (CDN77, `CDN77_API_TOKEN` /
  `CDN77_CDN_ID`) warns and exits 0 when unprovisioned, and cannot redden a run.
  `notify-canary-discord` (`DISCORD_WEBHOOK_URL`) does the same.
- `ci-review-comment.yml` skips PRs from forks (it needs a write token).

### Events created by `GITHUB_TOKEN` do not start workflows

GitHub does not start workflows for `push` (including tags) or `release`
events made with the default `GITHUB_TOKEN`. `workflow_dispatch` and
`repository_dispatch` are the exceptions; a run dispatched that way still
starts no `workflow_run` workflow when it completes. This is why:

- Release controllers start their follow-up builds with explicit
  `gh workflow run` dispatches (`release.py`, `skills-index.yml` → `deploy-site.yml`).
- Tags and releases that automation creates with `GITHUB_TOKEN` (canary
  tags, final `vX.Y.Z` receipts, GitHub release publication by the sequencer)
  do **not** start the `push: tags` / `release: published` triggers below.
  Those triggers fire only when a human or an App token creates the tag or
  release.
- `js-autofix.yml` pushes with an App token, so its pushes **do** start CI.
  Its concurrency group prevents a loop.

### Runners

`blacksmith-*` labels are Blacksmith runners (`2vcpu`/`4vcpu` for small jobs,
`8vcpu`/`16vcpu`/`32vcpu` for test suites and builds, `-arm` for native arm64). For the
CI jobs measured when right-sizing, a halving of the cores was kept only where the job got
less than 15% slower (a second halving, 16 → 8, was tried only for jobs under 10% at the
first); `catalog-tests` and `docs-site-checks` moved anyway (each added under a minute).
GitHub-hosted labels
are the org-created Windows arm64 larger runners (`windows-latest-8-core-arm`,
`windows-latest-16-core-arm`, `windows-latest-32-arm-core`): Blacksmith has no Windows arm64
runners. Jobs that launch the installed MSIX exe (the x64 MSIX smoke in
`desktop-bundle-smoke.yml` and the x64 packaged-bundle leg in `install-e2e-windows-bundled.yml`,
which runs the Windows signed-package acceptance) run on the standard `windows-2025`: a
Blacksmith Windows runner can deny `CreateProcess` on `C:\Program Files\WindowsApps\...\*.exe`
(`Access is denied.`). `tests/ci/test_msix_launch_runners.py` keeps them there. The arm64 OS tests run on 16 cores and the arm64 PM bundle on 8: most of their time
is setup or a native build that does not scale with cores.
No workflow runs on Intel macOS. Jobs that only run `docker buildx imagetools`
(manifest lists, alias promotion) set up buildx with `docker/setup-buildx-action`
and `driver: docker`, never `useblacksmith/setup-docker-builder`: its no-`cache-key`
fallback builder marks docker.io plain-HTTP, so the manifest PUT is redirected into a
GET and the commit 404s.
Image builds (`docker.yml` build, `sandbox-image.yml` build) pass one `cache-key` per
variant and architecture for every event. Blacksmith sticky disks are repo-wide per key,
so this relies on the org's sticky-disk **Branch Protection** (dashboard → Caching):
only default-branch push, schedule and `workflow_dispatch` jobs commit a disk, and a pull
request builds on a private clone that Blacksmith discards when the job ends.
PR checks can use a key before the workflow that names it merges, so a key first used
while protection was off may hold a PR-written snapshot: give the disk a new key (bump
the `image-vN` segment) rather than trusting it, unless protection was on from its
first use.

A cached apt layer keeps the Debian packages of the day it was built. `docker.yml` passes
the ISO week as the `APT_REFRESH` build argument, so the first build of a week installs
the current packages in the runtime image and later builds that week can reuse its layers.

---

## Regular CI: `ci.yaml`

**Name:** `CI`. **Required check:** `All required checks pass (v2)`.

### Triggers

| Event | Behaviour |
|---|---|
| `pull_request` (any branch, any path) | The classifier selects lanes from the PR diff. Full E2E lanes are forced **off**. With fewer than 300 changed files, PRs adding, modifying or renaming 1–6 `apps/desktop/e2e/core/*.spec.ts` files run the deflake pass (`--repeat-each=5 --retries=0`). |
| `push` to `main` | Every lane is on (a push has no PR diff, so the classifier fails open). E2E lanes are forced **off**. PR-only jobs skip. |
| `workflow_dispatch` | Every lane is on, **E2E included**. Inputs: `release` (strict gate), `strict_acceptance`. |
| `workflow_call` from `stable-release.yml` or `canary-e2e.yml` | `release: true` and `commit: <claim or canary commit>`. Every lane is forced on, E2E included, with the strict gate. |

There are no `paths:` filters: CI starts on every PR. The `detect` job
decides what runs.

### The `detect` job and lanes

`detect` runs `.github/actions/detect-changes`, which feeds the changed files
to `scripts/ci/classify_changes.py`. Each lane comes out as `true` or `false`.
The classifier fails **open**:

- An empty diff (push, dispatch, or a compare-API failure) turns every lane on.
- Any change under `.github/` turns every lane on.
- `python` is a denylist. It is off only when every changed file is provably
  prose, frontend-only, Docker meta, Nix-only, or catalog entry data.

Then a gate step in `ci.yaml` rewrites the result:

- The `e2e*` lanes are forced **false** unless the run is a release or a
  `workflow_dispatch`. A diff or a label cannot turn them on for a PR or a push.
- The PR-only `desktop_core_deflake` / `desktop_core_deflake_specs` outputs are
  active only on non-release `pull_request` runs that add, modify or rename
  1–6 `apps/desktop/e2e/core/*.spec.ts` files. Deleted specs and `*.unit.test.ts`
  don't count. At 300 changed files GitHub's compare API may truncate the list,
  so the pass skips regardless of how many specs are visible. When either limit
  skips a visible spec, detect writes a `::notice::` and a step summary.
  Pushes to `main`, manual dispatches and releases never run the pass.
- With `release: true`, every other boolean lane is forced **true**.

| Lane | Selected on a PR when the diff touches… (summary; see `classify_changes.py`) |
|---|---|
| `python` | anything not provably irrelevant to Python (includes `skills/`, `apps/docs/content/`, `apps/docs/scripts/`, `apps/docs/public/oauth/`, the model-catalog copies) |
| `python_prod` | as `python`, excluding `tests/` |
| `frontend` | `ui-tui/`, `web/`, `apps/` (except `apps/docs/`), `tests-js/`, root pnpm manifests (`package.json`, `pnpm-lock.yaml`, `pnpm-workspace.yaml`), the WhatsApp bridge, JS under `scripts/build/` |
| `rust` | `.rs`, Cargo files, bootstrap-installer crate paths |
| `catalog` | `plugin-catalog/*.yaml`, `agent-catalog/` (except scripts in `bundled/`), `contributors/emails/` (a diff with only these runs catalog tests **instead of** the Python suite) |
| `plugin_catalog` | any file under `plugin-catalog/` |
| `agent_catalog` | any file under `agent-catalog/`, `bundled/` included |
| `site` | the Fumadocs docs app (`apps/docs/`), the legacy `website/` model-catalog copy, `skills/`, `optional-skills/` |
| `bootstrap` | `install.sh` and its pin fragments and stamp |
| `desktop_updater` | `scripts/desktop-update/` and its Windows hand-off tests |
| `windows_arm64` | `pm/`, `hermes_platform/`, `pyproject.toml`, `uv.lock`, `setup-hermes.ps1`, `scripts/install.ps1` and its suites, `hermes_cli/main_desktop.py`, `hermes_cli/windows_ssh_runtime.py`, `scripts/desktop-update/`, Windows build-dep scripts |
| `remote_backends` | the SSH/Docker terminal backends, the terminal tool, their real-backend tests |
| `uv_lock` | `pyproject.toml` or `uv.lock` |
| `deps` | `pyproject.toml` |
| `scan` | Python files, `.pth`, setup hooks |
| `npm_lock` | `pnpm-lock.yaml` or any `package-lock.json` |
| `docker_meta` | Dockerfiles and Docker scripts |
| `docker`, `nix` | slow lanes, read by `docker.yml` and `nix.yml` (not by `ci.yaml`) |
| `e2e`, `e2e_upgrade`, `e2e_desktop_core`, `e2e_desktop_update` | computed, then forced off except on release or dispatch |
| `e2e_desktop_perf` | not from the diff: set by `detect` itself: on for a release run or a dispatch, off otherwise |
| `desktop_core_deflake`, `desktop_core_deflake_specs` | PR-only: 1–6 added, modified or renamed `apps/desktop/e2e/core/*.spec.ts` files and fewer than 300 changed files overall. Off on push, dispatch and release. |

A cross-language fixture (`_SHARED_FIXTURE_CONSUMERS`) also turns on the lanes
of every suite that reads it.

### Jobs and when each runs

| Job (check name) | Workflow | Runs when | Skipped when |
|---|---|---|---|
| Detect affected areas | inline | always | never |
| Python tests | `tests.yml` | `python` or `e2e` or `e2e_upgrade` | none of those lanes |
| ↳ `Run tests (1/6 … 6/6)` | | always inside `tests.yml` (deselects quarantined `python` entries; slice 1 runs any quarantined tests non-blocking and uploads JUnit flake reports) | |
| ↳ `e2e` | | `e2e` lane (release or dispatch; deselects quarantined `python` entries and runs any quarantined E2E tests non-blocking) | every PR and every push to `main` |
| ↳ `e2e-upgrade-plan`, `e2e-upgrade (shard)` | | `e2e_upgrade` lane (release or dispatch; deselects quarantined `python` entries) | every PR and every push |
| OS-specific tests | `tests-os.yml` | `python` or `desktop_updater` or `windows_arm64` or `e2e` or `e2e_upgrade` | none of those |
| ↳ macOS, Windows x64 | | always inside `tests-os.yml`; the real Windows hand-off tests only with `desktop_updater` | |
| ↳ Windows arm64 | | `windows_arm64` lane (path-gated on PRs; always on for push, dispatch, and release) | PRs outside ARM64 paths |
| ↳ Windows install + update E2E: `Plan Windows install + update journeys`, then one job per journey (a file, or each module-fixture group of a file with several: `scripts/ci/windows_journeys.py`) | `windows-install-update-e2e.yml` | `e2e_upgrade` (release or dispatch) | PRs and pushes |
| ↳ Windows E2E (real processes) | | `e2e` (release or dispatch) | PRs and pushes |
| Python lints | `lint.yml` (one job) | `python` or `frontend`; the job itself skips a frontend-only push | neither |
| ↳ Windows footguns + sibling guards, `ruff check --config ruff.toml .` (steps) | | `python` | frontend-only |
| ↳ code health ratchet (step) | | PR (Python and TS) | push / dispatch / release |
| ↳ ruff + ty diff gate (blocking on new production `ty` errors) | | PR and `python` | push, or frontend-only |
| JS & TS checks | `js-tests.yml` | `frontend` | no frontend change |
| Rust tests | `rust-tests.yml` | `rust` | no Rust change |
| Catalog tests | `catalog-tests.yml` | `catalog` | no catalog data change |
| Plugin Catalog CI | `plugin-catalog-ci.yml` | `plugin_catalog` | no file under `plugin-catalog/` changed |
| ↳ `structural` (schema of the whole directory) | | always inside `plugin-catalog-ci.yml` | |
| ↳ `pinned-source-validate` (the pinned SHA is reachable and the plugin passes `hermes plugins validate`) | | PR; its steps skip when no entry file changed. See [When a plugin's repository is down](#when-a-plugins-repository-is-down) | push, dispatch, release |
| Agent Catalog CI | `agent-catalog-ci.yml` | `agent_catalog` | no file under `agent-catalog/` changed |
| ↳ `structural` (schema of the whole directory) | | always inside `agent-catalog-ci.yml` | |
| ↳ `pinned-source-validate` (the pinned SHA is reachable and the package passes `hermes profile validate`; agents under `bundled/` are checked in place). Runs nothing from the submitted repository | | PR; its steps skip when no entry file changed. An author's outage is handled [as for a plugin](#when-a-plugins-repository-is-down) | push, dispatch, release |
| Remote terminal backends | `remote-backends.yml` | `remote_backends` | no backend change |
| Bootstrap installer | `bootstrap-installer.yml` | `bootstrap` | no installer change |
| Desktop core E2E | `e2e-desktop-core.yml` | `e2e_desktop_core` (release or dispatch) or `desktop_core_deflake` (PR touching 1–6 core specs) | PRs with no eligible specs, more than 6 specs or 300+ changed files; pushes to `main` |
| ↳ `Desktop core E2E (Linux, 1/10 … 10/10)` | | `e2e_desktop_core` (release or dispatch; one shard for a direct dispatch with selected specs; excludes quarantined `desktop-core-e2e` entries from blocking shards, runs them non-blocking on shard 1, and uploads Playwright JSON flake reports) | PRs and pushes |
| ↳ `Desktop core E2E deflake (Linux)` | | `desktop_core_deflake` (PRs adding, modifying or renaming 1–6 `apps/desktop/e2e/core/*.spec.ts` files; `--repeat-each=5 --retries=0`) | PRs with no eligible specs, more than 6 specs or 300+ changed files; pushes, dispatches and releases |
| Desktop update E2E | `e2e-desktop-update.yml` | `e2e_desktop_update` (release or dispatch) | PRs and pushes |
| Desktop perf (advisory) | `desktop-perf.yml` | `e2e_desktop_perf` (release or dispatch). Never required: not in `all-checks-pass`, and its job is `continue-on-error`, so a regression shows red without failing the release's `ci` result. Compares the commit under test with the previous canary/stable tag on the same VM; table in the step summary, JSON + Markdown in the `desktop-perf-<sha>` artifact | PRs and pushes |
| Docs Site | `docs-site-checks.yml` | `site` | no site change |
| Repository guards | `repo-guards.yml` (one job) | **always** | never |
| ↳ No committed infographics / profile archives / case collisions / large blobs / lazy_deps imports / stale icons / test quarantine manifest & SLA (steps) | | always | never |
| ↳ Deny unrelated histories (step) | | `pull_request` only | push, dispatch, release |
| ↳ Check contributors (step) | | `python` or `catalog` | neither |
| ↳ Check uv.lock (step) | | `uv_lock` | neither lockfile nor pyproject changed |
| ↳ JS lockfile diff, `pnpm-lock.yaml` and `package-lock.json` (advisory steps) | | PR and `npm_lock` | push, or no lockfile change |
| ↳ Prompt surface diff (advisory steps) | | PR and `python` | push, or no Python change |
| ↳ Lint Docker scripts (steps) | | `docker_meta` | no Docker meta change |
| ↳ Supply-chain scan / PyPI upper bounds (steps) | | PR and `scan` / `deps` | push, or neither lane |
| All required checks pass (v2) | inline | `always()` | never |
| ↳ CI timing report and execution budget check (advisory steps of the gate job) | | `always()`. Saves a baseline on `main`; makes a diff report on PRs and checks per-lane execution budgets (`scripts/ci/ci_budgets.json`) | never |

Steps inside one job keep what told the old jobs apart: the lane gate is the step's
`if:`, each guard runs whether or not an earlier one failed (`!cancelled()`), any red
step fails the job, and the `review-status-*` artifacts the live PR comment reads keep
their names. The jobs were split only by history: each paid its own checkout and a
full billed minute for a few seconds of work.

Not part of `ci.yaml`: the Docker image build, `nix flake check`, and the OSV
scan. Docker and Nix run in their own workflows. A reusable-workflow call
keeps the caller run "in progress", and GitHub refuses `gh run rerun` on a run
that is in progress, so one slow job would block reruns of the fast required
ones. OSV runs on a weekly schedule.

### The gate: `all-checks-pass`

`scripts/ci/required_results.py` reads `toJSON(needs)`:

- **Regular mode (PR / push / dispatch without `release`):** any non-success
  that is not an allowed skip fails the gate. Skips are allowed, except for
  the lane-bound consumers `tests`, `tests-os`, `e2e-desktop-core`,
  `e2e-desktop-update`, `remote-backends`, `catalog-tests`,
  `plugin-catalog-ci` and `agent-catalog-ci`: when `detect` selected their lane, they must succeed.
- **Cancelled duplicate (PR runs, `--allow-superseded`):** GitHub can deliver
  one push as two `pull_request` runs (seen when the push also dismisses a
  stale review). The per-PR concurrency group cancels the older copy, and
  branch protection requires the gate of every check suite on the SHA. A gate
  whose only non-successes are `cancelled` jobs passes when the Actions API
  shows a later-started (`run_started_at`, then higher run id) live or
  successful run of the same workflow, event, head SHA, head branch and head
  repository; that run's gate is the real verdict. (Fork runs carry no
  `pull_requests`, so the PR itself can't be matched; the same branch opened
  against two bases is not told apart.) Delegation only points forward, so the
  last run to start never passes by delegation, and a rerun never delegates
  (attempt 2 of a fork run approved after `action_required` counts as its
  first). A run cancelled while still waiting in the concurrency group never
  runs its gate at all, so it leaves no gate behind. Otherwise it fails as
  before.
- **Release mode:** every required job must be `success`. The PR-only checks are steps of `repo-guards`, which
  runs on every event, so they never reach the gate as a skip.

Branch protection requires only this check. The `(v2)` suffix is deliberate.
When a new job joins the required set, bump the version here and in the
`protect-main` ruleset together, so old greens on open PRs stop counting.

### When a plugin's repository is down

`pinned-source-validate` clones each changed entry from its author's repository,
so an outage there turns the required check red. It tries a clone up to three
times, ten seconds apart; a clone that reaches its ten-minute limit is not tried
again. If it still fails with `clone failed for <repo>`, wait for the repository
to come back and use **Re-run failed jobs** on the CI run. If it does not come
back, take that entry out of the PR. Deleting an entry clones nothing.

### Release mode (`inputs.release == true`)

| | Regular PR | Push to `main` | Manual dispatch | Release (`stable-release.yml`) |
|---|---|---|---|---|
| Lanes | diff-selected | all except E2E | all incl. E2E | all incl. E2E (forced) |
| E2E suites | off | off | on | on |
| PR-only jobs | on | skip | skip | skip |
| Gate | lenient | lenient | lenient (strict with `-f release=true`) | strict |
| Cancelled by a newer push | yes | orchestrator no; `ref`-keyed children (`tests.yml`, `lint.yml`, …) can be | orchestrator no; unpinned children can be on the same branch, even with `release=true` | no (`run_id` group) |
| Commit tested | PR merge ref | `main` head | dispatched ref | claim commit via `commit` |

### Triggering CI by hand

```sh
# Full CI on a branch, E2E included, lenient gate
gh workflow run ci.yaml --ref my-branch

# Same, with the strict release gate
gh workflow run ci.yaml --ref my-branch -f release=true

# Acceptance: let tracked known_failure gaps FAIL instead of xfail
gh workflow run ci.yaml --ref my-branch -f strict_acceptance=upd-txn
```

To get the Docker and Nix slow lanes on a PR without a dispatch, add the
`run-e2e` label (see [`label-rerun.yml`](#pr-helpers)). The label does **not**
turn on the E2E suites. Only a release or a dispatch runs them.

### Test-level flake quarantine and SLA

Known-flaky tests are tracked at the individual test level in
`scripts/ci/quarantined_tests.json` (CODEOWNERS-reviewed, max TTL **14 days**)
rather than waiving whole shards:

- **Blocking vs non-blocking split:** `e2e-desktop-core.yml` excludes
  quarantined `desktop-core-e2e` tests from the blocking shards via
  `--grep-invert` (`scripts/ci/test_quarantine.py`) and runs them in a
  `continue-on-error` observation pass on shard 1 so sibling tests stay
  blocking. Use the full `describe › title` path after `file.spec.ts::` for
  nested tests, not a title suffix. An explicit `specs` rerun or the PR `deflake`
  job includes quarantined cases, without starting the observation pass. A blocking
  `--last-failed` retry writes a separate JSON report so both attempts count.
  `tests.yml` (unit slices, Linux `e2e`, and `e2e-upgrade`) and
  `tests-os.yml` (`os-tests`, `os-tests-win-arm64`, `e2e-windows`) deselect
  quarantined `python` tests from blocking runs via
  `HERMES_TEST_QUARANTINE_MODE=exclude`, run matching quarantined tests in a
  same-host `continue-on-error` pass via `--quarantine-mode only` (zero
  overhead when no matching entries exist), and upload `flake-report-python-*`
  JUnit XML telemetry artifacts. Each unit and Linux E2E slice uploads its
  own report; only slice 1 runs the unsliced observation pass for its suite.
  The pass runs only when the blocking step
  (`id: blocking-tests`) ran, so a failed setup step skips it too.
- **Schema & SLA guard:** `repo-guards.yml` runs
  `scripts/ci/check_quarantine_manifest.py` on every PR/push/release to enforce
  the schema, confirm every referenced test file exists, and fail expired
  entries from `expires_at` on. From that UTC day the guard is red until the entry is
  renewed or removed; the runner keeps excluding the test meanwhile.
  An entry names one test: a whole file or class is refused.
  Validate locally with `just check-quarantine`.
- **Scope:** quarantine covers `e2e-desktop-core.yml`, `tests.yml` and `tests-os.yml`. `remote-backends.yml`, `bootstrap-installer.yml`,
  `catalog-tests.yml`, `docker.yml` and the Windows live and install/update
  workflows still run a quarantined test as blocking.
- **Flake telemetry watchdog:** `flake-watchdog.yml` runs daily at 08:15 UTC
  (and on manual dispatch, `dry_run=true` by default) via
  `python3 -m scripts.ci.flake_watchdog` (`scripts/ci/flake_watchdog/`) to
  aggregate paginated `flake-report-*` Playwright JSON and pytest JUnit XML
  artifacts across recent `main`, canary, and release runs, flag newly flaky
  tests (> 2% flake rate), expired SLAs, and healthy quarantined tests ready to
  unquarantine, and maintain a single bot-owned rolling `[flake-watchdog]`
  GitHub issue (verified by author and hidden body marker; auto-close is paused
  when report collection yields no usable data or fails, or a report is missing).

---

## Standalone PR / main checks

Each of these has its own run and its own check. They are not required by
branch protection.

| Workflow | Triggers | Runs / skips | Manual trigger |
|---|---|---|---|
| `docker.yml`, **Docker Build, Test, and Publish** | `pull_request`, `push: main`, `workflow_call` (stable) | **PR:** `mode` (phase + classification, one job) → `build` only when the `docker` slow lane is on (Docker meta, dependency manifests, `pm/`, `tests/docker/`, webapp build recipe, or the `run-e2e` label). Builds slim+desktop × amd64+arm64 and runs the docker integration tests. Never pushes. **Push to `main` on the upstream repo:** always builds, then `publish` (env `container-publish`) and `merge` push `:main` / `:main-desktop` only (never `:latest`). **Stable `release-phase: test`:** builds the claim commit, tests it (unless the claim has no `docker-tests` lane), and archives the exact image. **`release-phase: publish`:** pushes the archived bytes under the attempt ref and returns the manifest digest. No `release: published` trigger, on purpose. | none (`gh run rerun`) |
| `nix.yml`, **Nix flake check** | `pull_request`, `push: main`, `workflow_call` | `flake-check` runs when the `nix` lane is on (`nix/`, `flake.*`, dependency/npm manifests, `.github/`, `run-e2e` label). Every push to `main` turns it on. `release: true` forces it. | none |
| `pm-bundle.yml`, **PM Bundle** | `pull_request` on `pm/**` (not `*.md`), `scripts/bundles/**`, the Windows build deps, `uv.lock`, `pyproject.toml`, itself; `workflow_dispatch`; `workflow_call` (stable) | Stages and smoke-tests `hermes pm bundle` on linux-x64, linux-arm64, darwin-arm64, win32-x64, win32-arm64. There is no Intel macOS leg. | `gh workflow run pm-bundle.yml [-f ref=<sha>]` |
| `desktop-deps-warm.yml`, **Desktop dependency cache warm** | every 6 h `schedule`; `push: main` on the dependency locks, the Windows build deps, `scripts/bundles/desktop_toolchain.py`, the desktop cache transport, itself; `workflow_dispatch` | Upstream `main` only. Prepares win32-arm64 dependencies for the `desktop` producer (release runner label) and `payload-test` (pm-bundle's) and saves the exact keys those legs restore, so a release never compiles native sdists (obstore, cryptography) or re-uploads the snapshot. | `gh workflow run desktop-deps-warm.yml` |
| `termux-verify.yml`, **Termux verification** | `push: main` / `pull_request` on `scripts/termux/**`, `pm/**` (not `*.md`), `tests/scripts/test_termux*`, itself; `workflow_dispatch`; `workflow_call` (stable) | `contracts` and `tui` always run. `r2-provisioned` is skipped on PRs. `native-runtime` (arm64) runs only when R2 secrets exist or `release: true`. A release run fails loudly without R2. | `gh workflow run termux-verify.yml` |
| `sandbox-image.yml`, **Sandbox desktop image** | `pull_request` on its Dockerfile and smoke script; `workflow_run` of a successful Stable Release; weekly `schedule`; `workflow_dispatch` (`publish`) | `build`+smoke on the upstream repo only. `publish`/`merge` (push `nousresearch/hermes-sandbox:desktop`, plus `:v<version>-desktop` after a stable release) on those three, a dispatch only with `publish=true`; publishing builds skip the layer cache to pick up base and apt fixes. The weekly run rolls `:desktop` from main's Dockerfile, so a Dockerfile change reaches users within a week. Never on `main` pushes. | `gh workflow run sandbox-image.yml -f publish=true` |
| `windows-bundle-sdk.yml`, **Windows bundle SDK** | `pull_request` on the Windows bundle and signing scripts plus their tests; `workflow_dispatch` | Runs the real Windows SDK downloader on cold Windows runners. | `gh workflow run windows-bundle-sdk.yml --ref <branch>` |
| `codeql-canaries.yml`, **CodeQL canaries** | `pull_request` on `.github/codeql/**`, `codeql.yml`, itself, `scripts/ci/check_codeql_canaries.py` and `scripts/ci/codeql_alert_drift.py`; weekly `schedule`; `workflow_dispatch` | Calls `codeql.yml` with `canaries: true`: one full scan with the detection canaries in `.github/codeql/canaries` included, fails if any case gives the wrong result, uploads nothing. Also compares the alert counts with main's last scan (advisory). | `gh workflow run codeql-canaries.yml` |

---

## PR helpers

| Workflow | Trigger | What it does / skip conditions |
|---|---|---|
| `ci-review-comment.yml`, **CI review comment** | `workflow_run` of `CI`, `types: [in_progress]` | Polls the CI run and the sibling Docker run for up to ~50 min. Keeps one live review comment on the PR up to date. Always runs scripts from the default branch. **Skips** non-PR runs and PRs from forks. A first-time contributor's run starts it only after a maintainer approves it, because `in_progress` fires then. One poller per head repo+branch; a newer CI run cancels the old poller. |
| `plugin-catalog-trusted-tier.yml`, **Plugin catalog trusted tier** | `workflow_run` of the relay; `schedule` every 15 min | Posts the required `Plugin catalog trusted-tier approval` commit status on every PR head: failure while the PR adds a plugin or agent entry at `official`/`verified`, moves one onto, off or between those tiers, deletes one that had such a tier, renames its file or changes its `name`, `repo` or `subdir`, sets or changes `default`, changes `platforms`, `requires_hermes` or `category` on an entry with `default` on, takes a plugin or agent off `removed.yaml`, changes a bundled agent's package (`agent-catalog/bundled/`) or whether a listing uses one, deletes or renames a bundled listing, touches a catalog YAML file whose path is not all lower case, or leaves an entry carrying `reviewed_scan_findings` changed beyond its display-only keys, without an approval from teknium1 or unsupportedpastels; also when an entry, `removed.yaml` or the full file list cannot be read. Success otherwise. Not `pull_request_target`: that event ends in `startup_failure` in this organisation. Runs the default branch's script and reads the PR only through the API, so a PR cannot edit the gate judging it. The scheduled run judges again each open head whose gate run failed in the last 3 hours (GitHub's hourly API budget was used up) and that has no newer verdict. |
| `plugin-catalog-review-relay.yml`, **Plugin catalog review relay** | `pull_request` (opened, synchronize, reopened, edited); `pull_request_review` (submitted, edited, dismissed) | No logic, no permissions: its completion wakes the trusted-tier gate so every push and review re-evaluates the status. Its run title `Relay PR <n>` tells the gate which PR to read, since `workflow_run` carries no PR for a fork. |
| `label-rerun.yml`, **Label rerun** | `pull_request: labeled` | Only for the `run-e2e` label. Cancels the head commit's `ci.yaml`, `docker.yml` and `nix.yml` runs if they are still going, then reruns them. Their `detect` reads the live labels, so Docker and Nix build. Exits if the PR head moved. The E2E suites stay off. |
| `docker-preview.yml`, **Docker preview image** | `issue_comment` (`created`) | An `all-of-nous` member's exact `/preview <full head SHA>` builds that PR head and publishes it to Docker Hub (`nousresearch/hermes-agent`, `-pr<N>-` tags), with a "started" comment edited at the end. See [Preview images](#preview-images-preview). |

---

## Preview images (`/preview`)

`docker-preview.yml` builds the image of a pull request's head the way a release builds
`Dockerfile`, and publishes it to Docker Hub, `docker.io/nousresearch/hermes-agent` (the release
repository), as `v<base>-pr<N>-<sha7>` (slim) and `v<base>-pr<N>-<sha7>-desktop`, `linux/amd64`
only. `<base>` is the newest release reachable from the PR's merge-base with `main`. These tags
never move `latest`, `stable` or any release tag; release tooling refuses their shape. Preview
tags stay until someone deletes them; no job here deletes anything.

### Using it

To request a preview, review the PR's head commit, then comment `/preview <sha>` on the open PR
(forks included), where `<sha>` is that commit's full 40-character SHA in lowercase, as GitHub's
copy button gives it. The comment must be exactly `/preview`, one space and the SHA, with nothing
else: no other text or link and no space or line break before it. Spaces or line breaks after the
SHA are ignored, so pressing Enter before posting is fine. The commit must be the
PR's head when `auth` reads it: an older commit of the PR, or any commit that is not the PR's,
builds nothing. If you are an active `all-of-nous` member, the workflow replies once: "Preview
build started …" with the commit and run link, and edits that same comment when the run ends
(both image refs, a partial result, or failed/cancelled). A member's comment that starts with
`/preview` in any other form (a short SHA, uppercase, extra text or lines, or `/preview` alone),
or that names a commit that is not the PR's head, builds nothing and gets one short reply naming
the PR's current head SHA and the command for it. Only one preview runs per PR at a time: a
`/preview` while one is running is ignored with a short reply linking the running one; comment
again after it finishes. Comments from others get no reply and start nothing. Re-running a run is
refused and posts nothing; comment again. The run summary and the `preview-result` artifact carry
the same refs and digests.

The run builds only the commit named in the comment: if the head moved after the member reviewed
it, `auth` refuses the request before anything is built. A push or a close after `auth` stops the
publish if seen at the final check before tagging (see L11), and a new head gets new tags. This
workflow never overwrites a tag it finds (see L11 for the remaining race). A run that waits long
(for example for a runner) keeps the PR busy until it ends: cancel a stuck run to free the PR.

### How it works

| Job | Holds | Does |
|---|---|---|
| `auth` | environment `trusted-automation` (the repository's GitHub App, token limited to `members: read`), `contents: read`, `pull-requests: read` | Checks that a newly created comment by a user (not a bot) on attempt 1 is `/preview` and the full SHA, the commenter's `active` membership of `NousResearch/all-of-nous` with an App token limited to `members: read`, and that the named commit is the PR's head SHA (else no build, and the head for `notify`'s reply). |
| `admit` | `actions: read` | Decides whether another admitted run of the PR is still unfinished (ignored) or whether it cannot tell (could not start). One decision per PR at a time (group `docker-preview-admit-pr-<N>`, never cancelled); its own success is what the next decision looks for. |
| `ack`, `notify`, `finish` | `pull-requests: write` | Post the "started" comment, post the "ignored", "could not start" or "not started" (with the PR's current head) reply, and edit the "started" comment (by the id `ack` returned) when the run ends. |
| `plan` | `contents: read` | Base, version and tags from git data of the head; which variants the registry does not hold yet. |
| `build` | nothing | Runs the release pipeline's profile-export check (`scripts/ci/check_profile_archive_boundary.py` of the trusted checkout) on the PR tree, then builds each missing variant with BuildKit on `blacksmith-8vcpu-ubuntu-2404` into an OCI archive (a run artifact kept 1 day). Skipped on a re-run. |
| `publish` | environment `container-publish` (the release Docker Hub credentials), `contents: read`, `pull-requests: read` | Validates the archives offline, then per variant checks the PR is open at the same head, pushes the image by digest with no tag (`skopeo copy --preserve-digests`, digest verified), checks again that the PR is open at the same head and that the tag is absent, and only then writes this run's preview tag on that manifest (digest verified). A tag that already exists is never overwritten: it is `existing` when it holds the manifest digest this run built, or, for a variant this run did not build, when its platform and its six build metadata values (revision, source, version, PR, variant and base) are this head's (a metadata match, not a byte comparison); anything else is `conflict`. |
| `report` | `contents: read` | Job summary and the `preview-result` artifact; red unless both images are published. |

Security notes:

- Every job runs this workflow file and its tools from `github.workflow_sha`, the default-branch
  commit of the event, never from the PR. PR code runs only inside BuildKit on the `build`
  runner, which has no token permission and no secret.
- Nothing from the PR or the comment reaches a shell, an expression inside `run:` or a comment
  body: values reach the scripts through `env:` only, and each script validates them again.
- No job of this workflow can restore or save Actions caches (`cache-mode: none`);
  `issue_comment` runs are read-only on main's caches by default anyway.
- GitHub counts the members of child teams as team members
  ([team membership](https://docs.github.com/en/rest/teams/members?apiVersion=2022-11-28#get-team-membership-for-a-user)), so members of child teams of all-of-nous are admitted.
- Releases and previews share one Docker Hub credential (`DOCKERHUB_USERNAME` and
  `DOCKERHUB_TOKEN` in `container-publish`). It can write, and depending on its token scope (not
  readable without admin access) delete, tags in every repository that account can push: at
  least `nousresearch/hermes-agent` (including `latest`, `stable` and `vX.Y.Z`) and
  `nousresearch/hermes-sandbox` (`sandbox-image.yml`). The protections are code: only trusted
  code from `github.workflow_sha` runs in `publish`; the destination is a constant; the tag is
  re-rendered from trusted inputs; only validated archives are copied. The destination guard
  permits only this run's preview tag and the validated manifest digest in the preview repository.
  It does not guard against flaws in the archive parsers (`validate`, `skopeo`), which read the
  build's untrusted output in the job that holds the credential.
- Any active `all-of-nous` member's `/preview <sha>` can start a job holding that credential, by
  design.
- The App key in `trusted-automation` (`APP_PRIVATE_KEY`) carries every permission the App has,
  whatever the token request asks for. `auth` runs no PR code and passes the key only to the
  pinned `actions/create-github-app-token`. Adding Members: Read-only to the App also gives that
  read to every workflow whose token from that App has no `permission-*` limit (`catalog-core-imports.yml`,
  `catalog-dead-repos.yml`, `js-autofix.yml`, `language-packs-pin.yml`, `sign-pm-inputs.yml`); the org
  owner should know this before accepting it.
- Each `auth` and `publish` run records a deployment in `trusted-automation` and
  `container-publish` next to the release deployments; nothing reads them.
- Required reviewers added later to `container-publish` or `trusted-automation` would hold every
  `/preview` run. Rotating `DOCKERHUB_TOKEN` or `APP_PRIVATE_KEY` affects releases and previews
  alike.
- Inherited, by design: anyone in all-of-nous can build any open PR; anyone who can push `v*`
  tags moves the base release that later previews report. The run log, summary and artifact are
  public and show the requester's login.

### Maintainer setup (the workflow configures none of it)

1. **App permission**: an org owner adds Organization permissions → Members: Read-only to the
   repository's GitHub App (the one whose client id is `APP_CLIENT_ID` in `trusted-automation`,
   key `APP_PRIVATE_KEY`) and accepts the updated permissions for the NousResearch installation.
   This is the step that switches `/preview` on: until then every request fails closed in `auth`
   and nothing is built. Adding the permission also gives members read to every other
   workflow's token from that App that has no `permission-*` limit.

2. **Fork previews**: a member's `/preview <sha>` on a fork PR publishes that fork's commit under
   the official name, `nousresearch/hermes-agent:v<base>-pr<N>-<sha7>`, and anyone can pull it.
   The member's comment is the only gate: it names the commit the member reviewed, and only that
   commit is built. A push to the fork after the review makes the request build nothing. This is
   a deliberate choice: the enterprise team works from forks.

Nothing else to configure: `trusted-automation` and `container-publish`, with `APP_CLIENT_ID`,
`APP_PRIVATE_KEY`, `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`, already exist, and so does team
`all-of-nous`.

### After merge

`issue_comment` runs only the default branch's workflow file, so none of this can run before the
merge:

- The first `/preview <sha>` starts (no `startup_failure`), `auth` gets `trusted-automation` and
  `publish` gets `container-publish`, neither waits, and the "started" comment appears and is
  edited at the end.
- `/preview <sha>` by a member on a small PR and on a fork PR: both tags published, and the
  `preview-result.json` digests equal an anonymous manifest HEAD on `registry-1.docker.io`.
- A member's `/preview`, `/preview <sha7>`, `/preview <SHA>` in uppercase, or `/preview <sha>` of a
  commit that is not the head (an older commit of the PR, or one pushed over): one reply naming
  the current head, no build.
- A non-member's `/preview <sha>`, `/Preview <sha>`, `/preview please`, an edited comment: no
  reply, no build.
- A comment with a link containing `/preview`, or text before `/preview`: no run of this workflow
  starts.
- "Re-run all jobs", "Re-run failed jobs" and re-running one job: refused, nothing posted or
  edited.
- Two members within seconds on one PR: one "started" comment and one build; the other gets one
  "ignored" reply linking the first run.
- A second `/preview <sha>` on the same head: already published, a metadata match. Cancelling a run
  during `build`: its comment is edited to "cancelled".

### Limitations

- L1: Every comment creates a run. `issue_comment` has no body filter
  ([events](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#issue_comment)), so every new comment on an issue or PR creates a run whose jobs are skipped.
- L2: `notify` reads `admit`'s outputs after `admit` failed, and `auth`'s `refusal` and
  `current-head` after `auth` failed. GitHub does not state that a failed job keeps its outputs
  ([outputs](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#jobsjob_idoutputs)); if they are empty, the reply is the generic "could not start", or, for a
  command that named no head, there is no reply (nothing is built either way).
- L3: GitHub does not document how current the filtered run list is ([runs](https://docs.github.com/en/rest/actions/workflow-runs?apiVersion=2022-11-28#list-workflow-runs-for-a-workflow)). `admit`
  fails closed while the list does not show its own run; the `publish` group and the write-once
  check cover the rest.
- L4: A concurrency group keeps at most 100 pending jobs ([concurrency](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#jobsjob_idconcurrency)); an `admit` that
  GitHub cancels gets a "could not start" reply from `notify`.
- L5: More than 100 unfinished admitted candidates for one PR, or more than 300 unfinished runs per
  status, fail closed.
- L6: No exactly-once POST. If the "started" or reply POST times out after GitHub created the
  comment, it is not retried and never searched for, so that comment keeps its first text. A
  cancel during the ack POST can leave a "started" comment unedited.
- L7: Ignored, refused and not-started requests end red (`auth` or `admit` fails), and GitHub may
  email the commenter about the failed run.
- L8: GitHub does not document that the jobs API shows the first `admit`'s result before the next
  `admit` of the same PR reads it. A view that still shows that job running fails closed ('could
  not start'); only a view that does not list it at all could let two runs build, and then
  `publish` stays serialized and write-once.
- L9: `GITHUB_TOKEN` 1,000 requests/hour/repository is shared with all workflows
  ([D10](https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api?apiVersion=2022-11-28)). Exhaustion, or more than 100 runs of one PR, makes a member's request "could not
  start". That is never an unsafe proceed and never a cancel of an active run.
- L10: The `build` runner runs PR code inside BuildKit. A sandbox escape there would expose that
  job's runtime token, which can upload artifacts to the same run. `publish` validates them before
  any credential is present. The token has no cache access (`cache-mode: none`).
- L11: Docker Hub has no conditional push. `publish` pushes the layers and the manifest by digest
  first, with no tag (minutes for desktop), then rechecks that the tag is absent and that the PR
  is open at the same head, and only then writes the tag. This copy reuses the staged layers.
  GitHub's PR check and Docker Hub's tag write aren't atomic: a push or close after the final
  PR check can still leave a tag for the old head. A writer of the same tag
  inside that window would be overwritten by this run, unnoticed, or overwrite it (then the HEAD
  after the copy serves another digest and the variant ends `error`). Another run of the same PR
  cannot be that writer: `admit` admits one run per PR and
  the `publish` group `docker-preview-publish-pr-<N>` runs one `publish` of a PR at a time. A
  preview of another PR cannot: its tag holds its own PR number, and the destination guard ties
  every write to this run. The release pipeline cannot: its tag checks refuse the preview shape.
  Anyone else holding the Docker Hub token and pushing that exact tag is outside this guarantee.
  A run stopped before the tag leaves its staged manifest in the repository with no tag, reachable
  only by its digest; no job deletes it.
- L12: Checking an already-published tag reads its manifest and config anonymously; those reads
  count toward Docker Hub's anonymous pull limit per runner IP, so a second `/preview <sha>` of a
  published head can end `error` instead of `existing`. It never overwrites.

---

## Post-merge automation on `main`

| Workflow | Trigger | What it does / skip conditions |
|---|---|---|
| `js-autofix.yml`, **auto-fix lint issues & formatting** | `push: main` touching `*.js/cjs/mjs/ts/tsx` or npm manifests; `workflow_dispatch` | `generate-patch` (no write access) runs `oxlint --fix`. `apply-patch` (write access, never runs repo code) runs only when there are fixes. It pushes `bot/js-autofix` and opens an auto-merge PR. |
| `archive-inputs.yml`, **Archive pinned PM inputs** | `push: main` on `pm/lock.json`, `pm/artifact-mirror.json`, `scripts/termux/runtime_libs.json`, its script, itself; `workflow_dispatch`; `workflow_call(sha)` | Verifies every pinned HTTP input and archives it to R2 (env `release-signing`). The archive step is skipped with a notice when R2 secrets are missing. |
| `sign-pm-inputs.yml`, **Sign pinned Windows PM inputs** | `push: main` on `pm/lock.json`, `pm/artifact-mirror.json`, `pm/signed-artifacts.json`, `apps/desktop/scripts/sign-pm-directory.mjs`, its script, itself; `workflow_dispatch(force)`; `workflow_call(sha)` | Signs the Windows `llama.cpp`, `hermes-asr`, `whisper.cpp` and `chromium` ZIPs on Windows with Azure Trusted Signing (env `release-signing`), uploads verified immutable copies to R2 `signed/sha256/`, and opens/replaces a `bot/signed-pm-artifacts` PR via `trusted-automation` after a public HEAD check. Skips with a notice when R2 or Azure signing credentials are missing. |
| `deploy-site.yml`, **Deploy Site** | `push: main` on `apps/docs/**`, `website/**`, `skills/**`, `optional-skills/**`, `plugin-catalog/**`, `hermes_cli/data/revoked-skills.json`, itself; `release: published`; `workflow_dispatch` (`skills_index_run_id`, `rebuild_skills_index`) | `deploy-docs` (GitHub Pages, upstream repo only) runs on every trigger. `deploy-vercel` (Vercel hook) runs only on `release` or dispatch, **not** on path pushes. `publish-catalog-feeds` (`release-signing`) runs on `push` and dispatch on `main` (not `release`), so the scheduled skills-index refresh reaches the mirror too; only the newest such run uploads. It mirrors `model-catalog.json`, `plugin-catalog.json`, `skills-index.json`, `plugins.json`, `plugin-stars.json` and `revoked-skills.json` to R2 `api/`, then purges CDN77 with the release workflows' `cdn77 purge --since <run creation>`. Shared `pages` group, queued. |
| `deploy-docs-vercel.yml`, **Deploy Docs (Vercel)** | `push: main` on `apps/docs/**`, itself; `workflow_dispatch` | Upstream `main` only (a branch dispatch is skipped before it can take the concurrency slot). Uploads `apps/docs` (no Git history, so no page dates) as the `hermes-docs` production deployment (`hermesagent.com/docs`) and lets Vercel build it, since Vercel's own builds receive the microfrontends routing and a CI token cannot read it. Signs in through the Vercel OIDC policy `hermes-agent-docs-main` (this repo's `main`, `hermes-docs` only). Fails when production does not serve the new deployment (usually an Instant Rollback) or the installation page does not answer 200. Job-level `docs-vercel-production` group; a newer pending run replaces an older one, since each deploys the tip of `main`. |
| `skills-index.yml`, **Build Skills Index** | `schedule` 06:00 and 18:00 UTC; `push: main` on its script, `scripts/ci/skills-index-policy.json` or itself; `workflow_dispatch` | `build-index` runs on the upstream repo only. `trigger-deploy` dispatches `deploy-site.yml` with the new index, and only on schedule or dispatch (not on the path push). |

---

## Scheduled monitors

`language-packs-pin.yml` checks the public `NousResearch/hermes-language-packs` main
manifest every eight hours. Enable `LANGUAGE_PACKS_PIN=on` in core only after the
initial catalog entry lands and the packs are public. The main-only `trusted-automation`
App opens or updates `i18n/pin-language-packs-<current-pin>` for review; it never merges. The job
reads metadata only, not remote scripts. Preview against the local catalog with
`python3 scripts/ci/language_packs_pin.py --dry-run` from the repository root; the dry run
performs every check below and writes nothing.

Before proposing, the job stages the exact candidate pin with core's own native helper
(`scripts/bundles/language_packs.py`, the step native builds run). It fetches the pinned commit
into a bare repository with hooks off and copies only allowlisted data, so pack files never
run. A pin the helper rejects (an undeclared file, a new locale surface, a non-data manifest
key) is never proposed. Until that helper is on `main` the job refuses to propose at all.

Each run first closes proposals the pin has moved past, whether through a merged proposal or a
manual bump. It closes a PR only when the PR is open against `main` from this repository's
`i18n/pin-language-packs-<sha>` branch, `<sha>` is not the current pin, a bot opened it with
the workflow's title, and its commits are all by that bot. Its diff must change exactly the
`sha:` and `version:` lines of the catalog entry, starting from `<sha>`. Any PR a person edited
stays open for a maintainer. Branches are left in place; the next proposal uses a new name.

**Language pack handoff.** What a pin bump ships depends on the pack repository's sync, which
this repository does not run:

1. A core change adds or edits English strings on `main`.
2. `language-packs-sync.yml` in `NousResearch/hermes-language-packs` translates what changed
   since its `tools/language-packs/.source-sha` and pushes to the pack's `main`. Its
   `LANGUAGE_PACKS_SYNC` variable controls when it runs: `on` runs every eight hours,
   `manual` runs only on `workflow_dispatch`, and any other value runs nothing.
3. This workflow proposes the new pack commit. The PR body names the core commit the
   translations came from and links the English changes that are not yet synced.
4. A maintainer reviews the upstream compare link and merges. Native builds stage that pin.

Owner: when merging English changes, ask the pack maintainers to include them in the next sync.
In `manual` mode a pack maintainer reviews the preview and dispatches the sync before a pin
request (`gh workflow run language-packs-sync.yml -R NousResearch/hermes-language-packs`).
Until then new strings use the English fallback. Pack repository admins own that variable. Changes to locales or `requires_hermes`
are never proposed automatically; update `plugin-catalog/hermes-language-packs.yaml` by hand.

| Workflow | Schedule (UTC) | Other triggers | What it does |
|---|---|---|---|
| `canary-release.yml` | daily 06:41 | dispatch | See [Canary](#canary-releases) |
| `flake-watchdog.yml` | daily 08:15 | dispatch (`dry_run`, `days`, `threshold`) | Aggregates `flake-report-*` Playwright JSON and pytest JUnit XML artifacts across recent `main`, canary, and release runs; updates one rolling `[flake-watchdog]` issue for newly flaky tests (> 2%), expired quarantine SLAs, and healthy quarantined tests ready to graduate. |
| `skills-index.yml` | 06:00, 18:00 | push, dispatch | See above |
| `skills-index-freshness.yml` | every 4 h | dispatch | Upstream only. Opens an issue if `hermes-assets.nousresearch.com/api/skills-index.json` (the copy clients read first) is more than 26 h stale, missing, contains a retired source, or a source collapsed. Also checks CORS on `/docs/api/plugins.json`. |
| `docs-search-monitor.yml` | every 6 h at :17 | `workflow_run` after every **Deploy Site** and **Deploy Docs (Vercel)**; dispatch | Upstream only. Live Algolia and headless-browser probe of docs search. A red run is the alert. |
| `codeql.yml` | Mondays 07:45 | dispatch; called by `codeql-canaries.yml` | CodeQL scan of Python, JS/TS, Actions and Rust. Results go to the Security tab. Then compares alert counts with the previous scan; a failed scheduled run opens an issue. Setup: `.github/codeql/README.md`. |
| `codeql-canaries.yml` | Mondays 09:45 | PR (paths: the CodeQL setup), dispatch | Runs the `codeql.yml` scan with the detection canaries included, fails if a canary gives the wrong result, and uploads nothing. |
| `osv-scanner.yml` | Mondays 09:00 | dispatch | OSV scan of `uv.lock`, `pnpm-lock.yaml` and the nested `package-lock.json` files. Results go to the Security tab. Advisory (does not fail on vulnerabilities). Intentionally not per-PR. |
| `sandbox-image.yml` | Mondays 04:23 | PR (paths), `workflow_run` after Stable Release, dispatch | Upstream only. Rebuilds `nousresearch/hermes-sandbox:desktop` without layer cache so base-image and apt security fixes land between releases. See [standalone](#standalone-pr--main-checks). |

---

## Releases

There are three release paths, and none of them starts from a tag push:

| | Canary | Stable | One-off / channel build |
|---|---|---|---|
| Entry | `canary-release.yml` (daily cron or dispatch) → dispatches `stable-release.yml` | `python scripts/release.py release …` → dispatches `stable-release.yml` | `python scripts/release.py --build-commit REV [--channel NAME] --publish` → dispatches `desktop-bundled-release.yml` |
| Identity | `canary.<UTC>-v<stable>` claim tag, separate `hermes-canary` app | `rc.<N>-vX.Y.Z` attempt ref, then a `vX.Y.Z` receipt at publish | commit: `hermes-<sha7>` app; channel: `Hermes NAME` or stable branding |
| Tests | full Stable Release lanes except signed-package `upgrade` (plus diagnostic Linux and Hermes Light); scheduled runs report red suites without blocking publication, tracked by `stable-release.yml` (`track-canary-red`) | full CI (strict) + Docker + Nix + PM bundle + install/update E2E + signed upgrade acceptance, per the claim's lanes | native smokes |
| Publishes | canary feeds, canary Docker aliases (`:canary`, `:canary-desktop`), canary GitHub prerelease | Docker versioned tag → `stable`/`latest`, R2 stable feeds, App Installer, Store, APT, GitHub release | commit/channel pages under R2; never a feed or Store |

Long-form reference: `apps/docs/content/en/developer-guide/stable-releases.md`.

### Canary releases

`canary-release.yml`, **Canary Release**

- **Runs:** daily at 06:41 UTC, after stable advances, or by manual dispatch from the default branch.
- **Stable catch-up:** both stable publishers dispatch with `catch_up=true` and
  `require_green=false` after a verified advance or a successful recovery that
  finds the published head already in place. The tag job waits for any
  running Canary build, then compares the published versions. If Stable is
  ahead, it builds the later of the two published commits as a Canary, not
  the current tip of `main`. A catch-up skips pruning.
- **Skipped:** the `tag` job skips when dispatched from any branch other than
  the default branch (it would tag unmerged code). `prune` skips when `tag`
  was skipped or cancelled.
- **No new commits:** a nightly rebuilds the last claim's commit if Stable's version
  has increased. Otherwise it resumes an unpublished claim or does nothing.
- **Flow:** `tag` runs `release.py --canary --publish`, which pushes the
  `canary.<UTC>-v<stable>` claim tag, drafts the prerelease, and **dispatches
  `stable-release.yml`** (a separate run titled `Canary release <tag>`).
  `prune` deletes canaries older than 14 days (GitHub, plus R2 when secrets
  are present, keeping the live canary head and APT pool).
- **Status:** when the build finishes, `stable-release.yml`'s `notify-canary-discord` job posts
  one ✅ or ❌ line linking the run to the Discord channel behind the `DISCORD_WEBHOOK_URL` secret
  (environment `trusted-automation`). A cancelled run posts nothing, and
  neither does a re-run or retry of a canary already reported: one message per canary.
- **Manual:** `gh workflow run canary-release.yml` (on `main`).

### Canary E2E

`canary-e2e.yml`, **Canary E2E** (run name `Canary E2E on <commit>`)

- **Runs:** `workflow_dispatch` only (`commit`: a full SHA; empty tests the
  dispatched ref). Daily canaries run these suites inside **Stable Release**
  instead, where `track-canary-red` updates the `install-e2e-red` tracker.
- **Flow:** the same three calls `stable-release.yml` makes for its `ci`,
  `install-e2e` and `windows-live` lanes, with the same inputs, permissions
  and secrets (none), on the dispatched commit.
- **Effect:** reporting only; nothing is published. Its calls save Actions caches in the
  dispatched ref's scope, so `commit` must be in that ref's history; test an unmerged
  commit from its own branch (`--ref <branch>`).
- **Manual:** `gh workflow run canary-e2e.yml -f commit=<sha>`.

### Stable releases

`stable-release.yml`, **Stable Release** (run name `Stable release <tag>`)

- **Runs:** `workflow_dispatch` only, from the default branch, with
  `tag=<rc.N-vX.Y.Z>` (the annotated claim ref) and an optional
  `baseline-manifest`. Use `scripts/release.py` instead of dispatching by
  hand. It derives the version, pushes the claim atomically, creates the
  draft, and dispatches:

  ```sh
  python scripts/release.py release --commit "$(git rev-parse origin/main)" --bump patch --remote origin
  python scripts/release.py release … --only windows,docker      # lane subset
  python scripts/release.py release … --with termux --without install-e2e
  python scripts/release.py publish --version X.Y.Z --remote origin
  python scripts/release.py abandon --version X.Y.Z --remote origin
  ```

  Never dispatch it with a final `vX.Y.Z` tag. Never publish the draft from
  the GitHub UI.

- **What runs is decided by the claim's lanes, not by inputs or paths.**
  `admit` checks the tag object, the commit, and ancestry on `origin/main`,
  then reads the lane set from the claim message (`scripts/releases/lanes.py`).
  It outputs `lanes` and `jobs`. Every lane-controlled job has
  `if: fromJSON(needs.admit.outputs.jobs)['<job>']`. A job whose lane is off
  reports **skipped**, and the gate **requires** that skip. A job that ran
  although its lane was off also fails the release.

  | Lane (default) | Jobs it controls |
  |---|---|
  | `ci` (on) | `ci` → `ci.yaml` with `release: true` |
  | `docker` (on), `docker-tests` (on) | `docker` (test phase), `publish-docker` |
  | `nix` (on) | `nix` → `nix.yml` with `release: true` |
  | `pm-bundle` (on) | `pm-bundle` |
  | `termux` (off), `termux-checks` (on, only with `termux`) | `candidates-termux`, `termux-checks` |
  | `windows-live` (on) | `windows-live` → `windows-venv-e2e.yml` |
  | `install-e2e` (on) | `install-e2e` → `install-e2e.yml` (route `all`) |
  | `windows` (on), `windows-store` (on) | `candidates-win32-{x64,arm64,bundle}`, Store submission |
  | `macos-arm64` (on) | `candidates-darwin-arm64` |
  | `smoke` (on) | native smokes inside the candidate calls |
  | `upgrade` (on) | `transitions-*` and `windows-packaged` / `macos-packaged-*` (signed OLD→NEW). Also skipped when no published baseline exists. |
  | `bootstrap-version` (on) | `bootstrap-version` |

- **Order:** every gate and candidate starts right after `admit`. CI does not
  block the signed builds. `acceptance` is the single join that blocks
  publication. Then `publish-docker` and `publish-bundles` (desktop workflow,
  `release-phase: publish`), `publication`, and finally `complete`
  ("Stable release is green").
- **Concurrency:** group `stable-release`, queued, shared with publication.
- **Secrets:** called workflows get `secrets: inherit`, **except `ci.yaml`**.

`stable-release-publication.yml`, **Stable Release Publication**

- **Runs:** on `workflow_run` when **Stable Release** completes, or on a manual
  dispatch (`version`).
- **Skipped:** on `workflow_run`, the `reconcile` job runs only when the
  stable run **did not succeed**, was itself a `workflow_dispatch`, and came
  from this repo. A green run publishes from its own final job. A failed run
  gets its failed jobs rerun at once, at most twice (attempts 2 and 3). After
  that the claim is burned.
- **Manual:** `gh workflow run stable-release-publication.yml -f version=X.Y.Z`
  (this is what `release.py publish` does). It is idempotent, so you can run
  it again after a partial failure.

### Desktop bundles: `desktop-bundled-release.yml`

**Desktop Bundled Release.** This is the native build, sign, stage and publish
pipeline for darwin-arm64, win32-x64/arm64 (+ universal bundle and Store
bundle), and Termux. There is no Intel macOS (darwin-x64) build. The
linux-x64/arm64 groups build AppImages on tag builds only, as **diagnostic**
jobs: they stage to the tag archive and gate nothing
(`scripts.releases.job_groups.DIAGNOSTIC_JOBS`). On canaries, `stable-release.yml`'s
`publish-linux-updater` writes the Linux canary feeds only when both arches staged and passed
the diagnostic smoke and `publish-canary` succeeded; its failure blocks nothing. `desktop-release-light.yml`
builds and smokes Hermes Light, the default desktop download, for macOS, Windows and Linux on canary and
stable claims, signed as full Desktop is on each platform. On a canary it gates nothing, and `publish-light`
moves each platform's Light feed on its own. On stable, a red macOS or Windows job blocks `publishable`, Linux
never gates, `stage-light-evidence` records the AppImage smokes, and `Stable Release Publication`'s sequencer
moves the stable Light feeds once the release is public. A commit claim builds it with `--with light` (macOS and
Windows): its build legs get no R2 secret, and `stage-commit` stages from the controller's code. The Microsoft
Store package stays full Desktop.

| Mode | How it starts | Key inputs | Publishes |
|---|---|---|---|
| Canary tag | dispatched by `release.py --canary` from `canary-release.yml` | `tag=v…+canary.…`, `upload_release=true` | canary Windows/macOS feeds, Termux .deb, builds table, canary release |
| Stable candidate | `workflow_call` from `stable-release.yml` | `release-phase=candidate`, `jobs=<one group>`, `skip-tests` / `skip-signed` / `skip-store` / `windows-smokes-with-bundle` from lanes | stages to `releases/tag/<attempt>/` only, plus receipts |
| Stable publish | `workflow_call` (`publish-bundles`) | `release-phase=publish`, `manifest-sha256` | verifies candidate files; `stable-store` submits the Store bundle |
| Commit build | `release.py --build-commit SHA --publish` (default branch, maintainer) | `build_commit=<40-hex>`, `bundle_env` | `releases/commit/<sha>/` page; no feeds |
| Preview channel | `release.py --channel NAME --build-commit … --publish` | `channel`, `branding` | channel head CAS after every smoke passes |
| Disposable namespace (tests) | manual dispatch | `disposable_channel`, `build_commit`, `disposable_receivers` | allocation only, no native build |

Inside one run:

- Per-arch `*-release` vs `*-commit` build jobs are chosen by `validate`'s
  outputs. The matching `… result` job collapses them.
- `smoke-*` call **`desktop-bundle-smoke.yml`**. It needs a staged SHA and
  skips after a failed `validate`.
- `stage-receipt-*` run only for `release-phase=candidate`. `stable-*` jobs
  run only for `release-phase=publish`.
- `commit-builds-summary` runs only for commit builds. Release download tables
  and channel feeds are published from `stable-release.yml` (for both stable
  and canary).

Re-smoke an already staged artifact without rebuilding:

```sh
gh workflow run desktop-bundle-smoke.yml --ref <test-branch> \
  -f platform=win32 -f arch=x64 -f format=msix -f sha=<built commit> \
  -f commit-build=true -f public-base=https://hermes-assets.nousresearch.com/
```

### Install & update E2E family

| Workflow | Triggers | Notes |
|---|---|---|
| `install-e2e.yml`, **Install & Update E2E** | `workflow_dispatch`; `workflow_call` from Stable Release and manual Canary E2E (`route=all`) | "Can a user on a released version get to this commit?" `pick-releases` samples release tags (newest, oldest, spread; `tag-count` or `install-ref`). `generate-matrix` expands `scripts/sandbox/generate-e2e-matrix.mjs` into linux/windows/macos legs. The bundled legs need `windows-bundle-manifest` / `macos-bundle-manifest` and a matching `route`. **Never runs on PRs or pushes**; daily through Stable Release canary runs. |
| `install-e2e-run.yml` | `workflow_call` | Linux/OS-agnostic leg: real `curl \| bash` install, then update. Unsupported method pairs skip (grey). |
| `install-e2e-windows-run.yml` | `workflow_call` | Windows leg (Hermes-Setup.exe via AutoHotkey, `install.ps1`, app "Update now" under Playwright). Packaged-bundle arm only with `install-method=packaged-app`. Also called by stable for signed acceptance. |
| `install-e2e-macos-run.yml` | `workflow_call` | macOS leg (script installs, Hermes-Setup.dmg, packaged-bundle arm). Also called by stable. |
| `install-e2e-red.yml`, **Canary E2E red tracker** | `workflow_dispatch` (`run-id`, `dry-run` default true) | Manual preview or replay of `tests/install/e2e-assets/red-tracker.mjs`. Automatic tracking runs inside `stable-release.yml` (`track-canary-red`) after every `Canary release` run (skipping stable/cancelled runs and non-gating diagnostic builds): a red run opens or rewrites `install-e2e-red`, a green run closes it. |

```sh
gh workflow run install-e2e.yml --ref main -f route=all
gh workflow run install-e2e.yml --ref main -f route=windows-desktop -f install-ref=v0.21.5
gh workflow run install-e2e-red.yml -f run-id=<id> -f dry-run=false
```

### Other release-adjacent workflows

| Workflow | Triggers | Notes |
|---|---|---|
| `bootstrap-installer-build.yml`, **Bootstrap installer build** | `workflow_dispatch` (`ref`, `pin_branch`, `pin_commit`) | Signed Hermes-Setup.exe (Azure Trusted Signing) and notarized Hermes-Setup.dmg. Uploaded as run artifacts only, never published. No caches. |
| `live-providers.yml`, **Live provider canaries** | `push: tags v*`; `workflow_dispatch` (`filter`) | Live calls to real provider APIs, upstream only. Each case skips when its `LIVE_*_API_KEY` secret is missing. Tags pushed by `GITHUB_TOKEN` do not start it, and stable attempt refs (`rc.*`) do not match `v*`. In practice it runs on dispatch or on a `v*` tag a person pushes. `gh workflow run live-providers.yml -f filter='openrouter-anthropic'` |
| `sandbox-image.yml` | see [standalone](#standalone-pr--main-checks) | Publishes `:v<version>-desktop` and `:desktop` when Stable Release succeeds (`workflow_run`), `:desktop` weekly or on dispatch. |
| `deploy-site.yml` | see [post-merge](#post-merge-automation-on-main) | The Vercel deploy runs on `release: published` or dispatch. |

---

## Manual-only and iteration-branch workflows

These let you iterate on Windows behaviour without the rest of CI. Push to a
matching branch, or dispatch:

| Workflow | Branch pattern | Dispatch | Other callers |
|---|---|---|---|
| `windows-venv-e2e.yml`, venv-holder live E2E | `wine2e/**` | no | stable (`windows-live` lane), Canary E2E |
| `windows-install-update-e2e.yml`, install.ps1 + `hermes update` | `wine2e-install/**` | yes (`strict_acceptance`) | `tests-os.yml` (`e2e_upgrade` lane) |
| `windows-desktop-attach-e2e.yml`, Desktop attach to a running gateway | `wine2e-desktop/**` | yes | none |

```sh
gh workflow run windows-install-update-e2e.yml --ref <branch> -f strict_acceptance=upd-txn
```

---

## Full index

`R` = reusable only. `PR`/`main` = `pull_request` / `push: main`. `paths` = path-filtered.

| File | Name | Triggers | Called by |
|---|---|---|---|
| `agent-catalog-ci.yml` | Agent Catalog CI | R | ci |
| `archive-inputs.yml` | Archive pinned PM inputs | main (paths), dispatch, call | none |
| `bootstrap-installer-build.yml` | Bootstrap installer build | dispatch | none |
| `bootstrap-installer.yml` | Bootstrap installer | R | ci |
| `canary-e2e.yml` | Canary E2E | dispatch | none |
| `canary-release.yml` | Canary Release | cron daily 06:41, dispatch | none |
| `catalog-tests.yml` | Catalog tests | R | ci |
| `ci-review-comment.yml` | CI review comment | workflow_run(CI in_progress) | none |
| `ci.yaml` | CI | PR, main, dispatch, call | stable, canary-e2e |
| `codeql-canaries.yml` | CodeQL canaries | cron Mon 09:45, PR (paths), dispatch | none |
| `codeql.yml` | CodeQL | cron Mon 07:45, dispatch, call | codeql-canaries |
| `deploy-docs-vercel.yml` | Deploy Docs (Vercel) | main (paths), dispatch | none |
| `deploy-site.yml` | Deploy Site | main (paths), release published, dispatch | skills-index (dispatch) |
| `desktop-bundled-release.yml` | Desktop Bundled Release | dispatch, call | stable; commit/channel builds (dispatch) |
| `desktop-bundle-smoke.yml` | Desktop bundle smoke | dispatch, call | desktop-bundled-release |
| `desktop-deps-warm.yml` | Desktop dependency cache warm | cron 6 h, main (paths), dispatch | none |
| `desktop-perf.yml` | Desktop perf | dispatch, call | ci |
| `docker-preview.yml` | Docker preview image | issue_comment (created) | none |
| `docker.yml` | Docker Build, Test, and Publish | PR, main, call | stable |
| `docs-search-monitor.yml` | Docs Search Monitor | cron 6 h, workflow_run(Deploy Site, Deploy Docs (Vercel)), dispatch | none |
| `docs-site-checks.yml` | Docs Site Checks | R | ci |
| `e2e-desktop-core.yml` | E2E Desktop core | R | ci |
| `e2e-desktop-update.yml` | E2E Desktop update | R | ci |
| `flake-watchdog.yml` | CI Flake Watchdog | cron daily 08:15, dispatch | none |
| `install-e2e-macos-run.yml` | install-e2e macos leg | R | install-e2e, stable |
| `install-e2e-red.yml` | Canary E2E red tracker | dispatch | none |
| `install-e2e-run.yml` | Install & Update E2E (reusable) | R | install-e2e, macos leg |
| `install-e2e-windows-run.yml` | install-e2e windows leg | R | install-e2e, stable |
| `install-e2e.yml` | Install & Update E2E | dispatch, call | stable, canary-e2e |
| `js-autofix.yml` | auto-fix lint issues & formatting | main (paths), dispatch | none |
| `js-tests.yml` | JS Tests | R | ci |
| `label-rerun.yml` | Label rerun | PR labeled | none |
| `lint.yml` | Lint (ruff + ty) | R | ci |
| `live-providers.yml` | Live provider canaries | tags `v*`, dispatch | none |
| `nix.yml` | Nix flake check | PR, main, call | stable |
| `osv-scanner.yml` | OSV-Scanner | cron Mon 09:00, dispatch | none |
| `plugin-catalog-ci.yml` | Plugin Catalog CI | R | ci |
| `plugin-catalog-review-relay.yml` | Plugin catalog review relay | PR, PR review | none |
| `plugin-catalog-trusted-tier.yml` | Plugin catalog trusted tier | workflow_run(review relay), cron every 15 min | none |
| `pm-bundle.yml` | PM Bundle | PR (paths), dispatch, call | stable |
| `remote-backends.yml` | Remote terminal backends | R | ci |
| `repo-guards.yml` | Repository guards | R | ci |
| `rust-tests.yml` | Rust tests | R | ci |
| `sandbox-image.yml` | Sandbox desktop image | PR (paths), workflow_run(Stable Release completed), cron weekly, dispatch | none |
| `sign-pm-inputs.yml` | Sign pinned Windows PM inputs | main (paths), dispatch, call | none |
| `skills-index-freshness.yml` | Skills Index Freshness Check | cron 4 h, dispatch | none |
| `skills-index.yml` | Build Skills Index | cron 06:00/18:00, main (paths), dispatch | none |
| `stable-release-publication.yml` | Stable Release Publication | workflow_run(Stable Release completed), dispatch | none |
| `stable-release.yml` | Stable Release | dispatch | release.py |
| `termux-verify.yml` | Termux verification | PR/main (paths), dispatch, call | stable |
| `tests-os.yml` | OS-specific tests | R | ci |
| `tests.yml` | Tests | R | ci |
| `windows-bundle-sdk.yml` | Windows bundle SDK | PR (paths), dispatch | none |
| `windows-desktop-attach-e2e.yml` | Windows Desktop attach E2E | push `wine2e-desktop/**`, dispatch | none |
| `windows-install-update-e2e.yml` | Windows install + update E2E | push `wine2e-install/**`, dispatch, call | tests-os |
| `windows-venv-e2e.yml` | Windows venv-holder live E2E | push `wine2e/**`, call | stable, canary-e2e |

---

## Known dormant or inert paths

These match the YAML today and are listed so nobody mistakes them for live
coverage:

- **`archive-inputs.yml`** declares `workflow_call`, but nothing in this
  directory calls it.
- Some file header comments are older than the "E2E only on release or
  dispatch" rule. For example, `windows-install-update-e2e.yml` says it runs
  on every push to `main`. The `detect` gate in `ci.yaml` is authoritative:
  the E2E lanes are off for every PR and every push.
- The `push: tags` / `release: published` triggers (`live-providers`,
  `deploy-site` Vercel job) do not fire for tags and
  releases that automation creates with `GITHUB_TOKEN`.