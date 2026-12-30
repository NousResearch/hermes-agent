# Porting local skill changes into the upstream repo

**When this applies.** A profile-local tree has been repaired, extended or
merged, and the change is meant to ship in the hermes-agent repo — as a commit
on a branch, and eventually a PR. The repo is a FOURTH resolution universe
beside the live profiles and their archives, and it is the one the commit
lands in. Porting is not "push the local tree upstream": the two trees hold
different packages, resolve names against different inventories, and are
judged by different gates.

| Universe | What resolves there |
|---|---|
| Profile live tree | the packages that profile actually installed |
| Profile `.archive/` | dormant identities, unloadable by name |
| Repo tree (`skills/` + `optional-skills/`) | every package the repo SHIPS |
| `origin/main` | the tree the PR is opened against |

## The repo tree is its own resolution universe

**A profile-scoped repair is not automatically a repo defect.** The repo ships
optional packages the profiles never installed, so a name that is dead in
every local profile can be a live in-repo pointer. Porting the local repair
upstream DELETES a working cross-link from the shipped tree, and the
correction is invisible locally — every profile still looks right.

**Audit the repo tree with ONE root.** The frontmatter auditor's `--root`
list names PROFILES, and a package's target set is derived from which roots
contain it. The repo tree is a single universe, so it is one root — the repo
root. Passing `skills/` and `optional-skills/` as two roots invents a target
profile per root, and every package looks like it ships to two unrelated
trees, so the run reports findings the one-root run does not.

**Find the repo's OWN checkers before writing one — and search `tests/`, not
just the runtime modules.** A resolver may live in the standards test rather
than in `tools/`: upstream's `related_skills` resolution is in
`tests/skills/test_authoring_standards.py::test_related_skills_resolve`, not
in `tools/skill_linter.py` (the linter only warns that the field exists).
Concluding "upstream has no resolver" after grepping the runtime packages is
the error that sends a session off to build a duplicate.

**The repo's gate and the runtime do not use the same key.** The standards
test resolves each entry against the DIRECTORY names of shipped packages,
while the loader resolves a skill by its frontmatter `name:`. An entry has to
satisfy both, so verify it against each key before it lands.

**A name inside a fenced YAML example is NOT a live frontmatter entry.** A
scan that greps the file for backticked names finds illustrative values
(`related_skills: [other-in-repo-skill]`) inside a code fence and reports them
as dangling. Classify each candidate as ACTIVE FRONTMATTER or EXAMPLE before
counting it, and never "repair" an example — it documents the format.

## Reconcile against the tree you are committing INTO

**Measure line compatibility against `origin/main` before editing.** A
percentage of matching lines separates "additive port" from "conflicting
rewrite", and the local-only sections are exactly the contribution. Classify
each region — upstream-only, local-only, shared — rather than at file level.

**Preserve upstream's live values where the repo resolves them.** The local
copy emptied a `related_skills` list because the target was archived-only in
the profiles; upstream's tree resolves that same name, so upstream's entry
stays. "The local copy is empty" is not evidence the repo entry is wrong —
the two trees have different inventories.

**Byte-identity across the profiles proves the estate is CONSISTENT, not
COMPLETE.** A reconciliation that compares every installed copy against its
peers passes while the branch has never received a section all of them
carry — the section was written in the profiles and ported to nobody, and
no cross-profile digest check can see it because those checks compare
profiles to each other. Compare the branch's package against the INSTALLED
estate's CONTENT, not only against the branch's own history: content present
in every installed copy and absent from the branch is content the port still
owes, and it is invisible to every check that only compares the profiles
with one another.

**Re-filter any adopted frontmatter against the repo's own inventory.** An
entry upstream added may not ship; an entry upstream dropped may still be
present locally. Re-run the resolution against the tree you are committing
into and record every entry removed.

## Deciding WHAT to port

A difference between the installed estate and upstream is a CANDIDATE, not a
gap. Three questions decide it, and the first one is the one that catches
most.

1. **Which side is ahead?** A byte comparison tells you WHERE the sides
   differ; it does not tell you which side is ahead. Read the diff's opcode
   polarity with the INSTALLED side first: a `delete` opcode means the
   install holds the passage and upstream lacks it; an `insert` means
   upstream holds it and the install lacks it. An EMPTY hunk is the tell
   that the polarity is inverted — and an inverted polarity makes the port
   write upstream's own content back to upstream.
2. **Same generation, or different?** Run the strict-superset test: the
   install's file must contain upstream's text PLUS insertions, with no
   `replace` opcode anywhere. A `replace` means two DIFFERENT GENERATIONS —
   take the newer side wholesale for that file rather than unioning them,
   and never let a union resurrect the older generation's wording.
3. **Does the passage belong upstream at all?** Some installed content is
   deliberately local, and porting it changes upstream's product rather
   than closing a gap.

**Never date a candidate by MODIFICATION TIME.** A file rewritten today can
hold a generation from months ago, and a copy written yesterday can hold
text upstream added last week. Generation is decided by content (rule 2),
never by a timestamp — and mtime is not even consistent across the trees
you are comparing.

**Compare against the CURRENT upstream base, not a stale one.** A gap
computed against a base many commits behind produces false gaps (upstream
fixed it since) and false duplicates (upstream still carries it under a
MOVED path). Fetch first, then re-resolve every package's upstream path.

**Resolve each package's upstream path by EXACT CATEGORY PATH first, then
by a UNIQUE basename.** Upstream moves packages between `skills/` and
`optional-skills/`, so a package's directory is not a stable key; a
basename that matches more than one upstream package resolves to NOTHING
rather than to the wrong one.

**Exclude RETIRED packages from the live-gap set.** A package upstream
archived — or that exists only under an archive directory — is not a prose
gap to restore. Triage it as retired and leave it out, or the gap list
fills with entries that must never come back.

**A candidate that fails question 2 is a LOCAL REFRESH, not an upstream
port.** When the installed copy is simply an older generation of upstream's
own file, the fix is to update the local copy from upstream; porting the
local copy upstream would REVERT upstream. Port the passage, not the file.

**When upstream's generation is NEWER than the install's, the local lessons
are re-applied one by one onto upstream's text — never copied across.**
Copying the local file over upstream reverts the newer generation; the
portable unit is the LESSON. Re-apply each lesson onto upstream's newer
wording, in a home that EXISTS upstream, and resolve every path the lesson
names against upstream's own tree: a lesson pointing at a file the estate
holds but upstream does not ship is kept local or repointed at something
upstream ships, because a ported pointer into a file that is not there is a
dead instruction in the shipped tree.

### Not every candidate is a gap to port — exclude, and report

Report each exclusion as a line rather than dropping it silently:

- a **STRUCTURAL rewrite upstream has not adopted** (a chunked reference set,
  a rebuilt index) — that is upstream's layout decision, not a gap;
- a **whole local reference library written from the INSTALLED estate's point
  of view** — it needs rewriting for upstream's readers before it can be
  ported at all;
- a file that **DUPLICATES content upstream's own `SKILL.md` already
  carries**;
- a **NEW CODE PATH** (a script upstream never shipped) — a code change with
  its own review, not a prose gap;
- a package that is simply a **newer generation of upstream's file**.

### Porting mechanics once the candidate is approved

Merge as UPSTREAM'S BYTES PLUS the local blocks, and assert the result is
insert-only on upstream's side — the same union rule the cross-profile
merge uses. Then regenerate the docs pages for every changed `SKILL.md`,
keep only your own pages in the diff, and run the repo's gates on the
ported package before committing.

**Check a script's argument handling before passing a flag you have not
used.** A repo script that takes no `--help` treats the flag as noise and
does its FULL job: the skills-index builder invoked with `--help` crawled
the whole tree for minutes, then failed a gate on its own output while
producing no diff at all. Read the script's argument parsing, or run it
with no arguments, before adding a flag to a command you have not run.

## Porting to MORE THAN ONE upstream target

Two PRs against the same upstream repo are TWO targets, not one target with
two names: each branch has its own base, its own copy of the file, and its
own merge state. A port that resolves the upstream path once and merges once
mixes them.

- **Resolve the base ref PER TARGET.** Each branch sits on its own base, and
  the file may exist on one branch and not on the other. Read the TARGET's
  own copy at the TARGET's own base before deciding what the merge is; a
  merge computed against the wrong base either conflicts spuriously or
  silently lands on the other branch's text.
- **A file that exists only on ONE branch is that branch's local content.**
  Port it as such — never as a gap against `origin/main`, where it does not
  exist.
- **Settlement is per target AND per content too.** A file handled on one
  branch is still owed on the other; keep the settlement record per target
  and compute the pending set as the files unsettled on ANY target. One
  global "done" flag drops the work on the branch that never received it.
  Record the CONTENT HASH beside the settlement, because a settlement is
  void the moment the writer edits that file again — a name-only record
  leaves the second edit unported while the queue reports itself empty.
  The queue side of this rule lives in `references/cross-profile-skill-sync.md`.
- **Each target OWNS the packages that live on it.** A package that exists
  in full only on one branch must not be merged against the other branch's
  base: there it is a DIFFERENT generation, so the merge conflicts on
  every tick and the cycle reports a conflict no retry can clear. Route
  each file to the target whose tree holds that package and let the other
  target skip it — ownership is what makes a per-target queue decidable.
- **When BOTH sides rewrote the same line, the NEWER generation wins that
  line and the target's deliberate content stays.** A conflict on a line
  the writer changed and the target also changed is adjudicated by
  generation, not by copying a whole file over: take the newer wording for
  that line, leave the target's own deliberate content (a `related_skills`
  variant, a branch-specific section) untouched, and never copy the profile
  file over the target to end the conflict — that reverts upstream and
  destroys the target's content.

## Gates that decide admissibility

Run the repo's own gates on the ported package BEFORE the commit, and
BASELINE each advisory gate on the unmodified tree first — upstream's own
package can already emit warnings, so only NEW warnings are yours.

- **Authoring standards test** — hardline frontmatter plus `related_skills`
  resolution. A hard fail here blocks the PR.
- **Advisory linter** (`tools/skill_linter.py`) — soft body budget, reference
  file cap, forbidden filenames. Soft budget means advisory: a local body far
  over the budget is a size decision to report, not a gate.
- **Blob size ceiling** (`scripts/ci/check_blob_size.py` — OPTIONAL: that script ships with the repository, not with the skill) — bytes per file.
- **Profile-scope lint** (`scripts/check_profile_scope_patterns.py` — OPTIONAL: that script ships with the repository, not with the skill) —
  advisory, exits 0, and skips `skills/` and `optional-skills/` paths
  entirely, so a skill package is out of its scope by construction.
- **Docs contract** — the catalog and the generated per-skill pages must match
  the shipped set; regenerate and keep only your own package's pages in the
  diff.
- **Instruction/self-path resolution** — a reference file that names a skill
  the tree does NOT ship is a hard fail. Every skill name your new reference
  files mention must be checked against the shipped set, because a locally
  known name that upstream never shipped is a dangling instruction.

- **The repo's aggregate gate runner** — the repo ships one command that runs
  every local gate in sequence (lint, types, path literals, line endings,
  shebangs, code-health ratchet). Run it once before pushing rather than
  discovering the type or path gate one hook at a time; each hook reports
  its own slice, and a slice that passes says nothing about the next one.

## The repo has THREE gate layers, and passing one proves nothing about the next

The gates are not one list - they are three lists, run at three moments, and
they do not contain the same checks:

| Layer | When | Runs |
|---|---|---|
| pre-commit | `git commit` | the lint jobs (ruff over the staged files, shim moves) |
| pre-push | `git push` | the code-health ratchet plus fast guards |
| CI | on the PR | the same health ratchet, measured against the PR base |

So a commit that hooks cleanly is not a pushable branch, and a pushed branch
is not a mergeable PR. Run the NEXT layer yourself rather than discovering it
at the far end - the local hook returns the failure in seconds, CI returns it
in minutes.

**The code-health ratchet is the strictest layer, and it enforces rules the
linter does not.** Its blocking rules include per-function complexity (CC,
target 20 -- new code must meet the target outright), no blind
`except Exception` (BLE001), a `timeout=` on every `subprocess`/`urlopen`
(HX006), and a file-length cap (FILE_LINES, 2000 -- an over-cap file
becomes a `<stem>/` package). It measures NEW files against the base
revision, so inherited debt is not yours but new code is held to the target
from its first commit.

**Two more blocking checks sit beside it.** `ty` (types) fails the PR on a
NEW type error, and `no-tmp` fails it on a literal scratch path -- including
one inside a TEST FIXTURE string, which is waived per line with
`# no-tmp: ok -- <why>`. `scripts/check` (OPTIONAL: that command ships with
the repository, not with the skill) runs all of them locally.

**Waiving a health finding has its own syntax, and `# noqa` is not it.** The
ratchet ignores `# noqa`; the waiver is an inline comment naming the rule
and a reason: `# health: allow BLE001 -- <why>`.

**The ratchet also carries a file-length cap and a type check, and the type
check's remedy is to NARROW the optional, not to cast it.** `FILE_LINES`
caps a file at 2000 lines, and an over-cap file has to become a `<stem>/`
package. `ty` fails on a NEW type error, and its most common finding is an
attribute accessed on a value that may be `None` — `re.match(...)` returns
`Match | None`, so `.group(1)` on the result is a type error even where the
code path is safe. Fix it by checking the match result explicitly before
the access; a `cast` silences the checker without narrowing the value.

**A literal-path scan reads your PROSE as well as your code.** `no-tmp`
flags a scratch path anywhere in the tree, so a reference file that
DOCUMENTS such a path trips it exactly like a script that uses one.
Rephrase the prose ("a literal scratch path") rather than littering the
sentence with a waiver marker — a waiver sitting in running text reads as
noise to the next editor, and a fixture that genuinely needs the literal
keeps its marker.

**Activate the dev environment before committing or pushing.** The hooks
refuse to run without it and say so themselves; source the checkout's
activation script at the repo root (`source ./activate`) in the SAME shell
that runs `git commit` or `git push`, or run the hook command through that
activated shell.

**The hook lints the INDEX, not the working tree.** After fixing a finding
you must re-stage the fixed files, or the hook re-reads the stale staged
content, re-reports the same finding, and the fix looks like it had no
effect. Re-stage, then commit.

**Baseline a new gate against the repo's OWN comparable files before treating
its findings as yours.** Run the gate over the repo's existing sibling
packages first: files the project already ships are the baseline the gate
accepts, so a finding that fires on your files and not on theirs is yours.
This is the same discipline as baselining an advisory gate, applied to a
blocking one.

## Mechanical rewrites must be proven behaviour-preserving

A port that has to satisfy a stricter lint regime than the code was written
against - percent-formatting to f-strings, `os.popen` to `subprocess`, a
weakened hash - is a semantic change wearing a mechanical costume. Prove it:

1. Keep the pre-rewrite copy.
2. Run BOTH copies over the SAME inputs, with the same arguments.
3. Compare stdout, stderr and exit status byte for byte.

Two sources of diff are noise, not behaviour: **set and dict iteration
order** (run both sides with `PYTHONHASHSEED=0`) and **random temporary-path
names** that appear in stderr (normalise them before calling a run
different). Verify against the artefacts the script actually PRODUCES - a
report written over a real tree - not only against its self-test, because a
self-test exercises the happy path and can stay green while the report path
changed.

## Git mechanics

**A detached checkout is not a branch.** Read the branch name explicitly
(`git rev-parse --abbrev-ref HEAD`); `HEAD` alone is ambiguous. On a detached
checkout, create the branch from `origin/main`, not from the detached commit:
a commit made on a detached HEAD is unreferenced, and the detached base may
be thousands of commits behind, so the tree you audited is not the tree the
PR will be judged against.

**Measure the divergence before staging.** The count of commits between the
base and `origin/main` tells you whether the base is current; a base far
behind means the port must be re-checked against the newer tree.

**Read the upstream tree through a `git worktree`, not an archive
extraction.** A worktree gives a plain directory with the repo's own paths
and no binary-blob decode step; extracting an archive and decoding it as
text fails on the first binary blob and can abort with a decode error.

**Scope history probes by path and revision.** An unbounded pickaxe search
across all history can exceed the command timeout; bound it to the path and
the revision range you actually need.

**Stage by path, never the whole tree.** Unrelated workspace churn —
lockfiles, workspace manifests — belongs to other work, and a blanket add
sweeps it into the commit. List the paths you mean.

**Check push access before promising a PR.** Read the repository's push
permission and whether a fork exists. Report the access fact; do not create
a public fork unprompted.

**An OAuth push that touches a WORKFLOW FILE can be refused for a missing
scope, and SSH sidesteps it.** GitHub's OAuth tokens carry an explicit
`workflow` scope, and a push whose tree adds or modifies
`.github/workflows/**` is rejected without it — the refusal names the
scope, not the file, and the SAME branch pushes unchanged over SSH because
an SSH key carries no OAuth scope. So when the token's scopes are the
blocker, switch TRANSPORT rather than editing the tree: add an SSH remote
(`git remote add ssh git@github.com:<owner>/<repo>.git`) and push the
branch to it. Do not drop the workflow file from the commit to make the
push legal — that removes content from the PR to work around a transport
limit.

**Create the fork with `gh repo fork <owner>/<repo> --clone=false`.** The
`--remote` flag is REJECTED when a repository argument is given, so a
combined "fork and wire the remote" invocation fails on flag parsing rather
than on permissions - read the flag error before concluding the auth is
wrong. Add the remote as a separate step (`git remote add fork <url>`), push
the branch to it, and open the PR against the UPSTREAM repo with
`--head <fork-owner>:<branch>`.

## Report the commit by what it contains

- the files in the commit, and what was deliberately EXCLUDED;
- what was preserved from upstream and why (the reason belongs in the commit
  message, so the next editor does not "repair" it back);
- each gate run and its result, advisory warnings labelled as advisory;
- the access fact (push permission, fork state) if a PR could not be opened.

## The PR BODY is part of the deliverable, and it describes the FINAL state

When the port modifies the very guide or reference the PR body summarises,
the body is describing itself — and it goes stale the moment the guide
changes again. The refresh order is commit → push → body, because a body
edited before the last commit describes the previous generation.

**Refresh the body from the BRANCH, not from the worktree.** A body that
describes uncommitted bytes is worse than a stale one: it reads as accurate
and points at content the reviewer cannot fetch. Confirm the change is on
the branch (`git log --oneline HEAD..@{u}`; compare the branch SHA to
`gh pr view --json headRefOid`) before rewriting the body, and read the
BRANCH's copy of the guide — not the one still sitting in your worktree.

**Write the body to a file and apply it with `--body-file`, then read it
back.** A long body inlined in a shell string is mangled by shell quoting,
and the mangling is invisible until a reviewer sees it. The edit reports
success whether or not the text arrived intact, so verify with
`gh pr view --json body --jq '.body'`.

Mechanics for the body edit, the review-comment formats and the
verification checklist live in the `github` skill's
`references/pr-workflow.md`.

## A fork PR's CI sits at `action_required`, and YOU cannot clear it

A PR opened from a fork creates the upstream's workflow runs but does not
execute them until a maintainer approves. Read the run list in the UPSTREAM
repo (a `pull_request` workflow executes in the base repository, so the
fork's own run list looks empty).

**Establish that the approval is not yours to give before reporting the
wait.** Approval needs write access upstream:

```bash
gh api repos/<upstream-repo> --jq '.permissions'    # push:false => cannot approve
```

With `push`, `admin` and `maintain` all false, the approve endpoint is a
404 for your token and retrying it cannot succeed. The honest report is
"CI awaits maintainer approval" — not "green" (nothing ran) and not
"failing" (nothing failed). Make the report useful rather than a dead end:
name the pending runs and their head SHA, and offer the fork-side
`workflow_dispatch` against that same SHA, which runs the same checks
without the upstream's approval gate. State plainly that it is the same
workflow on the same commit and not the upstream's verdict.

## Pitfalls

- **Porting a local repair upstream deletes working cross-links.** The repo
  ships optional packages the profiles never installed; re-check every
  changed `related_skills` entry against the repo's own inventory.
- **A two-root audit invents target profiles.** The repo tree is one root.
- **A resolver in `tests/` is not a resolver in `tools/`.** Grep the whole
  tree, standards tests included, before concluding a gate does not exist.
- **An example in a code fence is not a frontmatter entry.** Classify before
  counting; never repair the example.
- **A local base thousands of commits behind `origin/main` is not the tree
  the PR is judged against.** Branch from `origin/main`, not from the
  checkout you happened to be in.
- **A blanket `git add` sweeps unrelated churn into the commit.** Stage by
  path.
- **Advisory gates report advisory findings.** Baseline the gate on the
  unmodified tree so upstream's own warnings are not attributed to your
  change.
- **A reference file naming a skill upstream does not ship is a hard fail.**
  Check every name your new files mention against the shipped set.
- **A clean pre-commit is not a pushable branch.** The pre-push hook runs a
  different, stricter gate set than the pre-commit hook, and CI runs that
  same ratchet - run each layer before calling the branch done.
- **The hook lints the INDEX, so a fix that was not re-staged is not seen.**
  Re-stage after every fix, or the hook re-reports the finding you just
  fixed.
- **A mechanical lint rewrite is a semantic change until proven otherwise.**
  Run the pre- and post-rewrite copies over the same inputs and compare
  stdout, stderr and exit status byte for byte.
- **A difference between the estate and upstream is a CANDIDATE, not a gap.**
  Decide direction by diff opcode polarity with the installed side first, and
  generation by the strict-superset test - never by modification time, and
  never by size ordering.
- **A candidate that fails the superset test is a LOCAL REFRESH, not a port.**
  Porting an older generation back upstream reverts upstream.
- **An OAuth push refused for a missing scope is a TRANSPORT problem, not a
  content problem.** Switch to SSH rather than dropping the workflow file from
  the commit.
