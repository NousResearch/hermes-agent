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

**Re-filter any adopted frontmatter against the repo's own inventory.** An
entry upstream added may not ship; an entry upstream dropped may still be
present locally. Re-run the resolution against the tree you are committing
into and record every entry removed.

## Gates that decide admissibility

Run the repo's own gates on the ported package BEFORE the commit, and
BASELINE each advisory gate on the unmodified tree first — upstream's own
package can already emit warnings, so only NEW warnings are yours.

- **Authoring standards test** — hardline frontmatter plus `related_skills`
  resolution. A hard fail here blocks the PR.
- **Advisory linter** (`tools/skill_linter.py`) — soft body budget, reference
  file cap, forbidden filenames. Soft budget means advisory: a local body far
  over the budget is a size decision to report, not a gate.
- **Blob size ceiling** (`scripts/ci/check_blob_size.py`) — bytes per file.
- **Profile-scope lint** (`scripts/check_profile_scope_patterns.py`) —
  advisory, exits 0, and skips `skills/` and `optional-skills/` paths
  entirely, so a skill package is out of its scope by construction.
- **Docs contract** — the catalog and the generated per-skill pages must match
  the shipped set; regenerate and keep only your own package's pages in the
  diff.
- **Instruction/self-path resolution** — a reference file that names a skill
  the tree does NOT ship is a hard fail. Every skill name your new reference
  files mention must be checked against the shipped set, because a locally
  known name that upstream never shipped is a dangling instruction.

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

## Report the commit by what it contains

- the files in the commit, and what was deliberately EXCLUDED;
- what was preserved from upstream and why (the reason belongs in the commit
  message, so the next editor does not "repair" it back);
- each gate run and its result, advisory warnings labelled as advisory;
- the access fact (push permission, fork state) if a PR could not be opened.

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
