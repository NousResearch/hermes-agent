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

**A lesson carried into upstream arrives with the ESTATE's FRONTMATTER attached, and that frontmatter is not part of the lesson.** A three-way merge operates on the WHOLE file, so the estate's `name:`, `platforms:` and `description:` ride along with the prose block being ported. Each must be re-derived against upstream's tree rather than accepted as merged: the estate's `name:` is often a LOCAL rename for the estate's own taxonomy, while upstream's `name:` is the identity upstream's tree resolves against, so importing the estate's rename makes every upstream pointer to that package dead; and the estate's `platforms:` is a LOCAL widening justified by extra guidance the estate's copy carries, while upstream's list is upstream's audited claim, so widening it to match a ported block over-claims support upstream never tested. **The lesson is the BODY; the frontmatter is the estate's, and it stays behind.**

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

**The rewrite anchor for that list must allow the INDENTED form.** The
field is nested under `metadata.hermes`, so a substitution anchored at
`^related_skills:` matches nothing, the filter silently does nothing, and
upstream's dead list ships unchanged. Anchor on `^\s*related_skills:` and
keep the indentation in the replacement.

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
4. **Does upstream already say this, in its own words?** A line the install
   carries and upstream's text lacks is not proof that upstream has no
   guidance on it — upstream may carry the same advice under its own
   naming, and a line-level diff cannot see that. Read upstream's
   surrounding passage before calling the passage missing. When upstream
   already covers it, port NOTHING; and if the install's version NAMES a
   skill (the estate's local name for a capability upstream ships under
   another name), porting it is worse than unnecessary, because the
   estate's name does not resolve in the repo's tree and becomes a dead
   instruction. Repoint the local copy at upstream's name instead.

**Classify every reported difference by whether it CAN resolve in the shipped tree, not only by which side holds it.** A checker that lists the lines a branch lacks produces, for a pointer section, the estate's own names for capabilities upstream ships under other names — and the upstream side's names may be no more resolvable than the estate's. Such a line can never be satisfied by any port, so it is not a pending item; it is an ADJUDICATION to record with its reason. Keep the pending set for lines that resolve upstream, and record the unresolvable ones as decided so the checker stops re-reporting them — a difference the port will never close is noise that buries the one it will.

**A pointer set broken on BOTH sides is not a gap — it is two dead sets, and porting either one swaps one break for another.** When the estate names a capability the repo does not ship AND upstream's own prose names a capability the repo does not ship, the diff line between them is a difference between two broken sets. Porting the estate's version imports a dead name to replace a dead name; the honest verdict is to port NOTHING from that section and to treat upstream's broken set as its OWN defect to fix in a separate PR. This is the pointer case of the rule above — the pass/fail test is not "does the estate's name resolve upstream" but "does EITHER name resolve in the tree that will ship".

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

**The estate's category path and upstream's are DIFFERENT trees, so build the
mapping explicitly rather than by string surgery.** The estate nests by
install taxonomy (a capability can sit two levels deep) while upstream
flattens it and prefixes the tier, so a mechanical "strip the category,
prepend the tier" rule resolves nothing and every package reports as
missing. Derive the mapping from the upstream tree itself — list upstream's
shipped packages and match on the frontmatter `name:`, then assert the
mapping resolves before trusting any count the checker reports. **A
comparison that reports EVERY package as missing is a broken path
expression, not a finding about the estate**, and the same failure hides
one genuine gap under a wall of false ones.

**A per-package file key is PACKAGE-relative; a tree path is
REPO-relative.** A scan that reports the lesson-bearing files of a package
as `SKILL.md` and `references/x.md` is reporting them relative to the
package directory — prefix the package path before looking them up in a
tree, or the lookup silently matches a DIFFERENT package's file of the
same name and the comparison reports content that was never there.
Compare the two sides like with like for the same reason: one side's
relative paths (`references/x.md`) against the other side's basenames
(`x.md`) never intersect, so every file reads as present on one side only.

**Exclude RETIRED packages from the live-gap set.** A package upstream
archived — or that exists only under an archive directory — is not a prose
gap to restore. Triage it as retired and leave it out, or the gap list
fills with entries that must never come back.

**A candidate that fails question 2 is a LOCAL REFRESH, not an upstream
port.** When the installed copy is simply an older generation of upstream's
own file, the fix is to update the local copy from upstream; porting the
local copy upstream would REVERT upstream. Port the passage, not the file.

**A `replace` opcode can ALSO mean upstream teaches a DEPRECATED API, and
that is a genuine upstream gap - the superset rule does not send it the
other way.** The strict-superset test reads a `replace` as "two different
generations", and the generation rule then refreshes the local copy from
upstream - which is right when upstream is simply newer, and WRONG when
the estate is the newer one. The tell is WHAT the replacement changed: a
reworded sentence is a newer upstream generation, but a swapped API name,
a renamed parameter, or a replaced flag is the estate carrying a
MIGRATION upstream has not absorbed. Classify the replacement before
applying the generation rule, and when it is an API migration, port the
migration onto upstream's file: BOTH the current API and the removal of
the superseded one. A port that teaches only the new call leaves upstream
still teaching the old one in the same file.

**Upstream's DEPRECATED API is a gap to port, but the estate's own
METADATA is not.** The two travel together in a single file diff and are
opposite verdicts: an upstream code sample calling a parameter that the
library renamed is content upstream should carry, while an estate-side
`name:` rename or a locally widened `platforms:` list is the estate's own
taxonomy and must not travel. Adjudicate the file's regions separately and
keep the metadata out of the port.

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
- a **WHOLE PACKAGE the estate holds and upstream never shipped** — porting
  it means ADDING a package to upstream (its frontmatter, its reference
  set, its generated docs page, its catalog row), which is a scope decision
  for the maintainers rather than a lesson port. Report the set with its
  size and let the owner choose, rather than letting a lesson-port pass
  quietly widen into a package-import pass;
- a package that is simply a **newer generation of upstream's file**.

### Porting mechanics once the candidate is approved

Merge as UPSTREAM'S BYTES PLUS the local blocks, and assert the result is
insert-only on upstream's side — the same union rule the cross-profile
merge uses. Then regenerate the docs pages for every changed `SKILL.md`,
keep only your own pages in the diff, and run the repo's gates on the
ported package before committing.

**The merge base for a port is the TARGET BRANCH'S FORK POINT with
`origin/main`, not a local snapshot.** Two jobs need two bases: a WRITER
delta (the installed copy changed since a known local baseline) merges
against that local baseline, while an ESTATE PORT (the installed copy
carries upstream's own text plus lessons) merges against the upstream
revision the branch forked from — `git merge-base <target-branch>
origin/main`. The wrong base reports every file as a conflict, and the
branch's CURRENT head is no better as a base: it already contains the
lessons, so merging against it drops them.

### A textual CONFLICT is not automatically a missing lesson

A three-way merge reports a conflict when the two sides touched the same
region — but a region can differ because the TARGET RE-WRAPPED the text,
not because the lesson is missing. A house style that wraps prose at a
fixed column means a lesson the target already carries can arrive with
every line re-wrapped, and `git merge-file` then reports hunks over text
that is present on BOTH sides. **Before adjudicating a reported conflict,
ask whether the target already carries the writer's LESSON, not whether
the bytes match.**

Test it semantically: split both files into paragraphs, normalise the
whitespace inside each, and assert that every paragraph the writer ADDED
is contained in the target. Containment is the test; byte equality is
not, because re-wrapping alone changes every byte of the paragraph.

**"What the writer added" is measured against the PRE-WRITER SNAPSHOT,
not against the current merge base.** The writer's contribution is the set
of paragraphs present in the writer's copy and absent from the snapshot
taken before its first change. Measuring it against the merge base asks
the wrong question: the writer's copy is stale relative to upstream, so
upstream's newer material reads as a writer DELETION, and the merge then
demands that the stale copy reproduce upstream's own text.

**Four controls prove the containment test DISCRIMINATES rather than always
passing.** The real case (target carries the additions) is true; a target
with one writer paragraph removed is false; a writer holding genuinely new
material absent from the target is false; a target unchanged from upstream
is false. A detector whose only positive case is the happy path cannot
tell "already ported" from "never checked" — it passes on everything.

**A CONTAINMENT test cannot tell a REWRITE from an ADDITION — align the writer's edits to the base by DIFF, not by membership.** Containment asks "is this paragraph present in the target?" and answers no for a paragraph the writer REWROTE, because the reworded text matches neither side. So a rewrite reads as a genuine conflict, and a resolver that treats it as an addition INSERTS THE REWRITTEN PARAGRAPH ALONGSIDE THE OLD ONE — two versions of the same advice, silently, in a file whose whole point is that each rule appears once. Align the writer's delta against the base by diff opcode instead: an `insert` is an addition to carry, a `replace` is a rewrite to resolve, a `delete` is a drop the writer made. That alignment is what makes the difference decidable.

**When both sides rewrote the SAME paragraph, the resolver must REFUSE rather than pick.** The alignment produces a paragraph the base no longer contains and that the target also rewrote: neither side has it, and merging either wording discards the other side's intent silently. That is a genuine disagreement, and it goes to human adjudication as a conflict — the resolver's job is to surface it, not to settle it by recency.

**Prove the resolver on a CONTROL SET that includes the cases it must REFUSE.** The happy path proves nothing: a resolver that returns the union of both sides passes the case where the target already carries the lesson and also passes every case where it should refuse. The controls must cover at least: the target already carries the addition (resolves, no duplication); the target is unchanged from upstream (resolves, no change); the writer's paragraph is REMOVED from the target (does not resolve); the writer's paragraph is genuinely new (resolves); the writer REWROTE a paragraph the target also rewrote (REFUSES); the writer rewrapped a paragraph without changing it (resolves, once); and a fenced code block spanning the edit (resolves, fence intact). A resolver that merges a paragraph both sides rewrote is the failure this set exists to catch, and it is invisible without an explicit refusal case.

**A resolver that REWRITES text must be validated on IDENTITY input before
it is used on a real conflict.** Round-trip the target's own paragraphs
through the wrapper and assert they come back byte-for-byte; only then
apply it to the writer's paragraphs. A wrapper that silently reflows or
truncates produces a resolution that looks plausible and carries the
damage into the branch.

**When both sides rewrote the same line, upstream's text is authoritative
where they overlap and the writer contributes only what upstream lacks.**
Keep upstream's own wording for every shared region — a broader auth
check, a newer command form — and carry the writer's paragraphs in as
additions, reflowed to the target's own house width rather than pasted at
the writer's width.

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
- **When a package's content MOVES to another target, move its ownership
  and its settlement with it.** Splitting one PR into two changes which
  target holds a package: the new branch becomes that package's owner, the
  original target stops claiming it, and the files are settled against the
  NEW target once its push lands. Leaving the old ownership in place
  routes the next edit to a branch that no longer carries the package,
  where the merge conflicts against a generation the branch never had.
- **When BOTH sides rewrote the same line, the NEWER generation wins that
  line and the target's deliberate content stays.** A conflict on a line
  the writer changed and the target also changed is adjudicated by
  generation, not by copying a whole file over: take the newer wording for
  that line, leave the target's own deliberate content (a `related_skills`
  variant, a branch-specific section) untouched, and never copy the profile
  file over the target to end the conflict — that reverts upstream and
  destroys the target's content.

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
  resolution. A hard fail here blocks the PR. The same test resolves the
  skill names a PORTED lesson routes to, so a lesson that points at a skill
  the repo does not ship fails there as a dangling instruction.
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

**The dangling-skill-name gate only sees BACKTICKED names in IMPERATIVE position, so a prose pointer list is NOT gated.** The standards test resolves a skill name only when it appears backticked after an imperative verb ("load the `NAME` skill"); a pointer list written as bold prose (`- **x** — what it does`) matches nothing, so a name in such a list ships dead without the gate objecting. **A port that touches a package carrying a "Complementary Skills" / "See Also" section must resolve that section's names against the shipped set ITSELF** — the gate that would have caught the break is silent about that surface. And upstream's own names in such a section can be just as unresolvable as the estate's, so "upstream already says this" is never evidence that the section is sound.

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

**A command example that genuinely NEEDS a scratch path uses the PORTABLE
form, which the scanner also accepts.** A shell example cannot be
rephrased the way prose can — the path is an argument the command takes —
so write it as `"${TMPDIR:-/tmp}/body.md"`: it resolves on every platform,
it is correct in the shells the skill teaches, and it carries no literal
scratch path for the scanner to flag. Three options, in order of
preference: rephrase prose that does not need the path, use the portable
form where the example needs it, and reserve the waiver marker for a test
fixture that must contain the literal.

**Activate the dev environment before committing or pushing.** The hooks
refuse to run without it and say so themselves; source the checkout's
activation script at the repo root (`source ./activate`) in the SAME shell
that runs `git commit` or `git push`, or run the hook command through that
activated shell.

**A gate that refuses to START is not a gate that FAILED — run it in the repo's environment.** The repo's check scripts are pinned tools, not system tools: a script whose shebang is `#!/usr/bin/env python3` picks up whatever `python3` the ambient shell resolves, and when that interpreter is older than the script requires, the script reports a version complaint and exits having judged NOTHING. The complaint reads exactly like a verdict on the change, and the effect is the worst kind — the lesson is blocked for a reason unrelated to it, and the run that would have carried it never happens. Run the gate through the activated shell (`source ./activate`) or through the repo's virtualenv, and read the interpreter's version in the SAME shell you ran the gate from before concluding anything about the content.

**A FRESH worktree carries no WORKSPACE DEPENDENCIES, and the pre-commit
hook then fails on the missing tool rather than on the code.** A worktree
created from an existing checkout holds the repository's tracked files and
none of its gitignored install output, so the hook that shells out to the
package manager's lint binary cannot resolve it. Restore the toolchain by
SYMLINKING each workspace's own dependency directory from the main checkout
into the worktree: the ROOT link alone is not enough, because each
workspace package carries its own installed tree and the lint recipe runs
from inside the package. The links are gitignored, so verify with
`git check-ignore` and confirm the working tree stays clean before
committing. Bypass the hook instead of restoring the tree and the skipped
gate is invisible to every later reader.

**A hook failure can leave the commit unCREATED while the command reports
success.** Check that HEAD actually moved and that the index is still
what you staged before concluding a commit landed; a hook that fails
after staging leaves the tree staged and recoverable, which is the safe
state to inspect.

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

**An OPEN port branch is REBASED onto the current base, not left stale.** A
branch left open long enough for `origin/main` to move carries a diff the
reviewer cannot read and a merge state measured against a base that no
longer exists. Rebase it onto the current base, re-run every gate layer
against the NEW base, regenerate the docs pages the moved base invalidated,
and prove the rebase changed the base rather than the contribution: the
branch's file set and inserted-line count must be unchanged, because a
skipped commit or a conflict resolved by taking the base side shrinks the
diff silently. Rewriting a pushed branch is a destructive action that needs
the user's explicit consent, and the push carries `--force-with-lease` so
a concurrent update is reported rather than discarded. Mechanics:
the `github` skill's `references/pr-workflow.md`.

**A consent prompt that TIMES OUT is not consent, and re-issuing the same
command is not the way to get it.** A destructive push blocked by an
unanswered approval has no owner yet - the absence of a response is not a
grant, and a second identical attempt is a second unconsented attempt, not
a retry of a transient failure. **Do not re-issue the blocked command,
rephrase it, or reach the same outcome through a different command.** Stop
and report: state the local head, the remote head it diverges from, and
the ONE command that remains, so the human can approve exactly that. A
prepared command and a clean tree are the deliverable; the push is the
human's action to authorise.

**Refresh the remote-tracking ref BEFORE a force-with-lease push, so the
lease holds an accurate expectation.** A lease compares against the
ref you last fetched, so a stale expectation either aborts a legitimate
push or, worse, authorises overwriting someone else's commit. Fetch the
target branch first, read the real remote tip, confirm the local head is
not a fast-forward of it, and only then offer the push - and when the
push is approved, verify the remote actually moved to the local head.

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
