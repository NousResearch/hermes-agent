# fork-sync: the three-branch update model

Status: steady-state automation for `elight/hermes-agent`.
Card: t_08d4ac5f. Code: `scripts/fork_sync_merge.py`. Tests:
`tests/scripts/test_fork_sync_merge.py`. Related: `docs/upstream-roll-forward.md`
(the manual release roll-forward) and `docs/fork-patches.md` (the patch ledger).

## The three branches

| Branch | What it is | Who may move it |
|---|---|---|
| `main` | production | only a merge of a PM-passed `nmm` |
| `upstream-main` | plain mirror of `NousResearch/hermes-agent` `main` | the automation, by **fast-forward only** |
| `nmm` (short for nr-merged-main) | `main` + `upstream-main` | the automation (merge commits), and PRs that fix what upstream broke |

Two laws the whole design rests on:

1. **The mirror carries no commits of ours.** If `upstream-main` cannot
   fast-forward, either someone committed to the mirror or upstream rewrote
   history. Both are human decisions, so the automation refuses and files a
   card (`Exit.NOT_FF`).
2. **`hermes update` may merge `nmm` into `main` only when every
   commit on `main` is already in `nmm` and the PM passed that exact
   commit.** `scripts/fork_sync_merge.py plan` prints the two booleans that
   answer that question (`main_in_target`, `nmm`).

## What each command does

```
python3 scripts/fork_sync_merge.py <command>
```

| Command | Effect | Exit codes |
|---|---|---|
| `merge-main` | fork `main` → merge into `nmm` → push | 0 ok/no-op, 10 conflict, 12 target moved under us |
| `sync-upstream` | fast-forward `upstream-main` from NousResearch `main`, then merge it into `nmm` | 0, 10, 11 mirror not fast-forwardable, 12 |
| `check-ci` | if the Woodpecker gate on `nmm`'s tip failed, file a card | 0, 13 CI failed |
| `report-deploy-fail` | the staging deploy automation's opener: one card per (track, SHA) deploy failure | 0 card accepted, 1 opener failed, 2 usage |
| `plan` | read-only JSON forecast: gap sizes, and whether merging upstream into fork `main` conflicts | 0 |

Global flags: `--dry-run` (log what would be pushed, write nothing),
`--state-dir`, `--fork-url`, `--upstream-url`, `--source-branch`,
`--mirror-branch`, `--target-branch`. The last three exist so the test rig can
point the same code at a throwaway fork pair; leave them alone in production.

The script keeps **its own clone** under the state dir (default
`~/.hermes/fork-sync/hermes-agent`) and refuses to run if that clone's
`origin`/`upstream` are not the URLs it was configured with. The canonical
development clone is never a merge surface (`docs/upstream-roll-forward.md`
Step 4).

## Where the branches come from (bootstrap, one-time)

`sync-upstream` creates `upstream-main` itself when the fork branch is missing
(`event=mirror_created`). `nmm` it will **not** invent — the first
run says so and stops:

```
event=error reason=fork branch nmm does not exist; bootstrap it first (docs/fork-sync.md)
```

What was actually done here, and what it means, is smaller than "merge upstream"
— the gap was far too large for one merge, so the target branch starts as
nothing but our own `main`:

```
nmm   e94a8aaca2   == fork main at bootstrap time; upstream NOT yet merged
upstream-main    6626c16874   == upstream/main at bootstrap time (mirror, zero commits of ours)
```

Both were created by pushing a SHA, which is a fast-forward branch creation:
no history was rewritten, no merge was invented, and neither branch claims a
parentage it does not have. Two consequences, both intended:

- The first `sync-upstream` tick will try to merge the entire upstream delta at
  once (~4,900 commits when this was written). Do not arm the sync cron before
  the gap is landed in steps.
- `merge-main` is already useful today: it keeps `nmm` containing
  every commit of `main`, which is the precondition the `hermes update` rule
  checks. It is idempotent, so it is harmless while the upstream work is still
  ahead of us.

How to land that gap safely is its own section below ("Landing a big gap in
human-sized steps").

## Cron wiring

Three script jobs on the box that runs the fork (Linux only — the lock uses
`fcntl`). `--no-agent` means the script *is* the job: no LLM, zero token cost,
and a non-zero exit marks the run failed.

`--script` takes a path **under `~/.hermes/scripts/`** and no arguments, so each
subcommand needs a one-line wrapper. They live in this repo
(`deploy/fork-sync/`) and are copied or symlinked onto the cron box:

```bash
# ~/.hermes/scripts/fork_sync_merge_main.sh
#!/bin/sh
exec python3 /path/to/hermes-agent/scripts/fork_sync_merge.py merge-main
```

```bash
# Automation A — every push to main lands in nmm within 15 min
hermes cron create '*/15 * * * *' --name fork-sync-merge-main --no-agent \
  --deliver local --script fork_sync_merge_main.sh

# Automation B — weekly upstream pull; change the cadence by editing the cron line
hermes cron create '10 6 * * 1' --name fork-sync-sync-upstream --no-agent \
  --deliver local --script fork_sync_sync_upstream.sh

# Failure card for CI — CI itself files nothing; this watches the target tip
hermes cron create '*/30 * * * *' --name fork-sync-check-ci --no-agent \
  --deliver local --script fork_sync_check_ci.sh
```

`--deliver local` keeps a recurring job from messaging anyone on a green tick
(`--no-agent` delivers the script's stdout verbatim, and green ticks are
silent). Proven by a card, not by a chat message: the failure paths file
their own card, and `hermes cron runs <job-id>` shows the exit status.

Prove the wiring with `hermes cron run <job-id>` and read the run output: a
healthy tick prints one or two `event=` lines and exits 0.

**What is armed today: nothing.** The wrappers resolve
`${FORKSYNC_REPO:-/home/claude/repos/elight/hermes-agent}` and that checkout sits
on `main`, which does not contain `scripts/fork_sync_merge.py` until this PR is
merged. Arming the jobs before the merge is arming them to fail. Order after
merge, in one sitting:

```bash
git -C /home/claude/repos/elight/hermes-agent pull --ff-only origin main
ln -s /home/claude/repos/elight/hermes-agent/deploy/fork-sync/fork_sync_*.sh ~/.hermes/scripts/
hermes cron run <merge-main job id>     # expect: event=... exit 0
```

Arm `fork-sync-merge-main` and `fork-sync-check-ci` immediately: both are safe
against the un-merged gap (see the bootstrap section). Leave
`fork-sync-sync-upstream` unarmed until the upstream gap has been landed in
steps, or the first Monday pulls 4,900 commits at once. It will fail safely —
abort, target untouched, one card — but that failure is avoidable noise.

## Ship order for this change

The CI lane is the part with a sequencing trap: the poller builds a branch's
head **as that head was when the build started**, so a `nmm` commit
made while `nmm-suite.yaml` is still not on `main` gets polled, sees only
`gate.yaml`, and runs the fast lane. Concretely, this happened during development:
the bootstrap tip `e94a8aaca2` carries `ci/woodpecker/manual/gate`, not the suite.
Therefore:

1. merge the PR to `main`;
2. land something on `main` (any merge commit) so `nmm` advances onto
   a commit whose tree contains both lane files;
3. check `gh api repos/elight/hermes-agent/commits/<new-target-tip>/status` and
   expect the suite context `ci/woodpecker/manual/nmm-suite`, not the gate.

Step 3 is the only proof that requirement 4 of the card ("Woodpecker runs the
full suite on every new `nmm` commit") is live rather than intended.

## CI: two lanes, one commit each

Woodpecker on llmbox has no webhook (ADR-222) — a poller watches every branch
head and asks the server to build, so builds arrive as `manual` events. That is
also why a build means "the branch head when the build started", and why
`check-ci` reads the verdict back from GitHub's commit-status API rather than
trusting a timestamp.

| File | Runs on | Label | Content |
|---|---|---|---|
| `.woodpecker/gate.yaml` | every branch and PR **except** `nmm` | `fast` | `scripts/check --base <merge-base>` (~165 s) |
| `.woodpecker/nmm-suite.yaml` | commits on `nmm` only | `slow` | `scripts/check`, then `scripts/run_tests.sh` — the full suite |

The split is deliberate. The suite is large (~65,000 collected tests across
~1,500 files) and no wall-clock figure for it is quoted here on purpose: the
first honest number comes from the first real run of this lane on the `slow`
agent, and whoever reads that number should write it in this paragraph. Making
every PR in the fleet queue behind it would train everyone to ignore CI. The
server runs two labelled agents, `fast` and `slow` (verified through
`/api/agents`), so the long suite gets its own slot.

The poller publishes the verdict to GitHub as a commit status — measured on
three recent fork commits, each carrying `ci/woodpecker/manual/gate` with
`state=success`. That is what makes `check-ci` possible at all.

`nmm` is *excluded* from the fast lane rather than left to it: on
that branch the fast lane's diff against `main` is exactly the upstream merge,
and the suite file runs the same `scripts/check` with the same base as a subset
of its work. One commit, one verdict.

`check-ci` matches any status context starting `ci/woodpecker/`, so it reports
the suite lane (`ci/woodpecker/manual/nmm-suite`) exactly as it reports
the gate lane.

## Branch locks: what GitHub actually enforces

Both `upstream-main` and `nmm` carry a branch-protection rule:

```
allow_force_pushes = false      allow_deletions = false      enforce_admins = true
```

`main` deliberately carries no rule: PR merges are the only writer there and the
merge button has to keep working.

Three things worth recording, because each one cost a probe to learn:

1. **Deletion is enforced through the API too.** `DELETE /git/refs/heads/<b>` on
   a locked non-default branch returns `422 Cannot delete this branch`, even for
   the repo owner. Measured twice on throwaways carrying the identical rule
   (`elight/t08d4ac5f-lockprobe`, `elight/t08d4ac5f-lockprobe2`, both since deleted).
2. **A forced update is refused on every route we can reach.** Measured
   2026-12-05 on `elight/t08d4ac5f-lockprobe2`: a git push of a diverged commit is
   refused by the transport with `GH006: Protected branch update failed — Cannot
   force-push to this branch`, and `PATCH /git/refs/heads/<b>` with `{"force":
   true}` is *also* refused, `422 Cannot force-push to this branch`. An earlier
   probe had seen the REST route succeed and this doc recorded that hole; GitHub
   has since enforced the lock on the REST route too, and the re-probe confirms it.
   The rule-set API remains unavailable here anyway (`POST /rulesets` answers
   `403` on private repos and `500` on this public fork).
3. **A normal push still lands with `enforce_admins = true`.** Same probe: the
   owner pushed an ordinary fast-forward commit to the locked branch with the
   rule fully on. This is what lets the automation write merge commits to `nmm`
   under the lock; the lock blocks only forced updates and deletion. If GitHub
   semantics ever change, `merge-main` will fail loudly (push refused -> exit 12),
   never silently.

One API shape note, so nobody rediscovers it: on a personal repo the classic
`PUT /branches/<b>/protection` endpoint rejects `restrictions` in every form
(`{}` → "`teams`, `users` weren't supplied"; with arrays → "Only organization
repositories can have users and team restrictions"). The payload that lands is
the one that sends `"restrictions": null` explicitly.

## Landing a big gap in human-sized steps

`sync-upstream` always applies the *whole* upstream delta. That is right for a
weekly tick and wrong for the first one: when this program started the fork was
~4,900 upstream commits behind, and one merge of that size is not reviewable and
not debuggable when it goes red. The card's rule is a few hundred upstream
commits per step, each its own PR into `nmm`, each green in CI.

A step is a plain merge of a chosen upstream commit, not of the mirror tip:

```sh
STEP=<upstream sha a few hundred commits along>
$SCRIPT --state-dir "$TMPDIR/fork-sync-step" --dry-run plan | python3 -m json.tool
git -C ~/.hermes/fork-sync/hermes-agent merge-tree --write-tree --no-messages \
    refs/remotes/origin/nmm "$STEP"        # rc 0 => this step is clean
```

`plan`'s `upstream_merges_cleanly` forecasts against `nmm`, never
against `upstream-main`: the mirror is not a merge surface, and forecasting
against it reports "clean" for a gap that will actually conflict. If the step
conflicts, shrink it until `merge-tree` is clean, then perform the merge on a
branch and open a PR. Conflicts get resolved the way `docs/upstream-roll-forward.md`
requires — never by deleting one side — and the branch is merged by the reviewer.

Note what is *not* automated here on purpose: nothing in the cron set picks the
step size or performs a partial merge. Choosing where to cut is an engineering
decision, and the automation must not be trusted to make it.

## Standing rule: `.github/**` conflicts resolve KEEP-DELETED

One exception to "never resolve a conflict by deleting one side" (which
`docs/upstream-roll-forward.md` requires everywhere else): the fork deleted
`.github/workflows/` and `.github/actions/` because house CI is Woodpecker, so
any upstream-sync merge conflict under `.github/**` resolves **KEEP-DELETED** —
the delete side wins, and the fork never restores Actions files (card
`t_f19ab9cf`).

A **clean re-add** of those paths (no text conflict) is not a conflict but is
equally forbidden: the divergence ledger's `house-deleted` rows turn the
Woodpecker divergence guard (`scripts/check_upstream_divergence.py`) red on any
tree that tracks `.github/workflows/` or `.github/actions/` again. The
resolution is to delete the resurrected files — never to annotate the ledger row
and ship. The kept `.github/` files (`CODEOWNERS`, issue/PR templates,
`actionlint.yaml`, `blob-size-allowlist.txt`, `dependabot.yml`, `scripts/`)
remain upstream-owned and follow the normal rules.

## Dormant upstream release and CI tooling

These paths are upstream-owned and kept on purpose, under the normal
fork-sync rules: no `# house:` marker, no divergence-ledger row. But nothing
on this fork runs them — the Woodpecker gate (`gate.yaml`, `nmm-suite.yaml`)
never invokes them, and the GitHub Actions workflows that used to are
house-deleted (card `t_f19ab9cf`):

- `scripts/release.py`, `scripts/render-builds-table.py`, `scripts/releases/`
  — upstream's release machinery.
- `scripts/ci/skills_index_watchdog_issue.py`, `scripts/ci/skills_index_probe.py`,
  `scripts/ci/catalog_dead_repos.py`, `scripts/ci/live_comment.py`,
  `scripts/ci/pr_diff_report.py`, `scripts/build_skills_index.py` — the
  GitHub-robot helpers upstream's workflows called (issue openers, PR
  commenters, index builders).
- `tests/install/e2e-assets/red-tracker.mjs`,
  `website/docs/developer-guide/stable-releases.md`, and the tests of the
  scripts above.

They are kept because upstream churns these paths heavily: in the 60 days to
2026-12-13, `upstream/main` had 163 commits touching `scripts/releases/`,
341 touching `scripts/ci/`, and 139 touching the release tests
(`tests/scripts/test_release*`). Deleting them the KEEP-DELETED way would turn
every upstream merge into delete/modify conflicts.

**Do not run `scripts/release.py` or anything in `scripts/releases/` on this
fork.** They start GitHub Actions workflows the fork deleted
(`stable-release.yml`, `desktop-bundled-release.yml`). The repo has two
remotes, so `resolve_push_remote` demands an explicit `--remote`, and neither
answer ends well: with `origin` the script pushes the release tag and runs
`gh release create` against `elight/hermes-agent`, then fails when it
dispatches the missing workflow; with `upstream` it does the same against
NousResearch's repository.

The fork does not publish releases. `main` is production, and installs
receive updates from `main` via `hermes update`: unconfigured official
checkouts track `stable`, forks keep `main` (see the
`hermes_cli/update_channel.py` docstring).

The issue text and URLs inside these scripts still name the deleted
workflows (as does `plugin-catalog/README.md`'s weekly-PR paragraph). They
stay exactly as upstream wrote them; do not "fix" the references.

## Reading the log

One logfmt line per decision, so `grep event=merge` answers "what moved".
The lines that matter:

| Event | Meaning | Action |
|---|---|---|
| `merged` | merge commit pushed; `merge_commit=`, `source=`, `target=` | none |
| `noop_already_contains` | target already has the source | none, idempotent |
| `mirror_created` / `mirror_fast_forwarded` / `mirror_current` | mirror legs of `sync-upstream` | none |
| `dry_run_merge` / `dry_run_push` | `--dry-run`, nothing written | none |
| `conflict` | merge aborted, target untouched, card filed | resolve on a PR into `nmm` |
| `push_rejected_remote_moved` | someone else moved the target mid-tick; lease refused the push; card filed | read the other push, re-run |
| `mirror_not_ff` | mirror law broken; card filed | human decides which side is wrong |
| `ci_failed` | gate red on the target tip; card filed | fix on `nmm` |
| `ci_ok_or_pending` | no failing Woodpecker context | none (pending stays silent) |
| `card_cli_missing` | `hermes` not on PATH, the card was **not** filed | fix PATH |

Every card uses an idempotency key (`fork-sync:<kind>:<sha>`, or
`<kind>:<target sha>:<conflicted-paths hash>` for merge conflicts), so one
break gives one card no matter how many ticks hit it.

## Recovery runbook

**Conflict (exit 10).** The target was left exactly as found; the card lists
the conflicted paths (read before `git merge --abort`, so the list is real).
Resolve on a branch off `nmm`, as a PR, with the full suite green.
Never resolve by deleting one side. Record each file's verdict in
`docs/fork-patches.md`. The next tick merges cleanly on its own.

**Target moved (exit 12).** A human or another job pushed to `nmm`
while the merge was running. Nothing was written — the push was leased to the
tip we actually merged onto and the server refused it. Read what landed, then
re-run the same command: it merges onto the new tip.

**Mirror not fast-forwardable (exit 11).** Check `git log upstream-main
--not upstream/main` on the fork. If our commits are on the mirror, they are
in the wrong place: move them to a branch and get them into `main` by PR.
If upstream rewrote history, escalate to Evan — resetting the mirror is his
call, never the automation's.

**CI red (exit 13).** The card carries the failing contexts, the CI links, and
both SHAs. Fix on `nmm` through review; `main` is untouched either
way.

## Push safety, and why the card's wording says "never force push"

Every write carries `--force-with-lease=refs/heads/<branch>:<tip-we-merged-onto>`.
That is *not* a force-push: it is a conditional write that the server refuses
unless the branch still points at the commit we based our merge on. Without it
the invariant "a rival push leaves the target untouched" is unachievable — a
rival commit that lands between our tip check and our push becomes a silent
first parent of our merge commit, every later check passes, and we would have
pushed a merge of work nobody reviewed. The plain `git push` fallback that a
tip check tries first is kept for the clearer log line. The behaviour is
pinned by `test_remote_moved_during_merge_refuses_push`, which races a rival
push against the automation using a `pre-push` hook in the automation's own
clone.

## Failure cards: one break, one card

Every way this automation can break opens exactly one card on board
`hermes-agent` (assignee `code-monkey`, priority 100), deduplicated by the
kanban idempotency key. One break gives one card, not one per cron retry:
while the card is open, repeats log `event=card_filed` against the *same*
kernel-held task; after a human closes it, a fresh failure of the same
signature opens a fresh card (a relapse deserves its own card).

| Break | Idempotency key | Title says |
|---|---|---|
| merge conflict (`main` → `nmm`) | `fork-sync:main->nmm:<nmm tip>:<conflicted-paths hash>` | `merge conflict` + both SHAs |
| merge conflict (`upstream-main` → `nmm`) | `fork-sync:upstream-main->nmm:<nmm tip>:<conflicted-paths hash>` | same |
| mirror cannot fast-forward | `fork-sync:mirror-not-ff:<upstream tip>` | the SHA it tried to adopt |
| target moved under us mid-merge | `fork-sync:<lane>:<target sha>` | the refused SHA |
| Woodpecker failed on `nmm` | `fork-sync:ci-fail:<nmm tip>` | CI failure + SHA |
| staging deploy failed | `fork-sync:deploy-fail:<track>:<sha>` | `Deploy failure [main\|nmm]: <stage> at <sha>` |

Merge-conflict keys are the one place the key is *not* the source SHA. One
standing conflict outlives many cron ticks while `main` keeps landing PRs, so
its key is the target state: the `nmm` tip plus a hash of the sorted
conflicted paths (`conflict_key_suffix()` in the script). Ticks during one
standing conflict fold into the open card; a moved `nmm` tip (the previous
conflict was resolved, or other work landed) or a changed conflicted-file set
(a genuinely new conflict) files fresh. The card body names the blocked
source and target tips of the tick that opened it, and every later tick books
its own `event=conflict source=… target=…` line, so the ledger still shows
which tips stood blocked.

Card bodies carry the evidence a resolver needs without opening a second
tool: conflicted files or failing test contexts, the CI link, and the `main`
and `upstream-main` SHAs involved.

Two honesty rules in `file_card()`:

- The kanban CLI's exit code is the receipt. Exit 0 logs
  `event=card_filed task=<id>` (the kernel holds the card — new or deduped);
  non-zero logs `event=card_cli_failed rc=…` and the command exits 1. A
  card we never opened is never booked as opened.
- Smoke-test failures are **not** this lane. They arrive through the Direwolf
  poller on production (card t_abdcc422) as
  `Smoke failure [track]: <test> at <sha>`. This automation covers merge
  conflicts, CI failures on `nmm`, and deploy failures.

Deploy failures are reported by the deploy script through
`deploy/fork-sync/deploy_report_failure.sh <track> <sha> <branch> <stage>
<ci-link|''> <log-file|''>`. The report path never waits for the merge lock
(a wedged merge must not silence the cards) and files even when the private
clone is broken (the body then says `unknown (clone unavailable)` rather
than not existing). `FORKSYNC_KANBAN_BOARD` overrides the target board so
live proofs run the real CLI path against a scratch board; production never
sets it.

## Testing

```bash
python3 scripts/run_tests.sh tests/scripts/test_fork_sync_merge.py
```

Twenty tests build a complete throwaway fork pair from local bare repos in
`pytest`'s `tmp_path`, with fake `gh`/`hermes` on `PATH` and
`FORKSYNC_CARD_MODE=print` so the card the automation *would* file is printed
as JSON and asserted on. Nothing in the suite can reach github.com, which is
the seam that keeps test junk off the real elight branches (the t_f974061f
lesson). Live experiments on real remotes need a throwaway fork **pair** too.
