# Syncing skills between Hermes profiles

Skills are per-profile: `~/.hermes/skills/` for `default`, `~/.hermes/profiles/<name>/skills/` for each named profile. `skills_list` and `skill_view` only ever see the current profile's tree, so a skill another profile relies on is invisible until you read the files directly.

**A skill-managing WRITE lands in the ACTIVE profile only, so it DIVERGES a package that must stay byte-identical.** `skill_manage` (and `skill_view`) resolve against the current profile's skills root, so a patch to a package that also lives in sibling profiles leaves those copies on the older bytes — and the estate's byte-identity check then reads the sibling as a defect to reconcile, when it is really this session's own write. **After editing a package that ships in several profiles, treat the sibling copies as needing a propagation write, and say which profiles still hold the old bytes** — a synchronized package edited in one profile and left alone in the others is the same "the file was edited in one profile and never propagated" finding the profile-local rule above describes, in the other direction.

Use this when a profile has drifted behind the default profile and needs a subset of its skills — not a wholesale merge.

## Procedure

### 1. Inventory both trees

Compare file sets, not just directory names, so you know exactly what a copy will bring across:

```bash
python3 - <<'PY'
import os
def files(root):
    out = {}
    for dp, _, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            out[os.path.relpath(p, root)] = os.path.getsize(p)
    return out

src = os.path.expanduser('~/.hermes/skills')
dst = os.path.expanduser('~/.hermes/profiles/<name>/skills')
s, d = files(src), files(dst)
print('source-only:'); [print('  ', k) for k in sorted(set(s) - set(d))]
print('dest-only:');   [print('  ', k) for k in sorted(set(d) - set(s))]
print('both, differing size:'); [print('  ', k) for k in sorted(set(s) & set(d)) if s[k] != d[k]]
PY
```

Write the inventory to a file rather than a heredoc when the gateway lifecycle guard is in play — see the heredoc pitfall in the SKILL.md.

### 2. Check collisions before copying

A destination path that already exists is not a free overwrite. List the planned targets against the destination tree and classify each as free, identical, or a real conflict that needs the user's decision.

### 3. Back up the destination skill directory

```bash
mkdir -p ~/.hermes/profiles/<name>/cache/scratch/<skill>-sync-backup
cp -R ~/.hermes/profiles/<name>/skills/<skill>/. ~/.hermes/profiles/<name>/cache/scratch/<skill>-sync-backup/
```

Overwriting `SKILL.md` deletes the destination's own sections. The backup is what lets you restore them.

### 4. Copy `SKILL.md`, `references/`, and `scripts/`

Use the trailing-slash form so contents land inside the destination rather than nesting a second copy of the directory:

```bash
cp "$SRC/SKILL.md" "$DST/SKILL.md"
cp -R "$SRC/references/." "$DST/references/"
cp -R "$SRC/scripts/." "$DST/scripts/"
```

`cp -R "$SRC" "$DST"` where `$DST` already exists creates `$DST/<name>/<name>/…` — a nested duplicate that still answers to the same skill name and doubles every file count. Prefer the `/.` form, or delete the destination directory first.

### 5. Verify nothing was lost, and that "missing" content was relocated

A diff showing destination-only lines does **not** mean content was dropped. Upstream often restructures a long inline block into a new reference file. Before concluding anything was lost, grep the newly copied references for the substance:

```bash
grep -rn "<the phrase that disappeared from SKILL.md>" "$DST/references/"
```

Only report content as lost after the reference files have been searched for it.

### 6. Restore the destination's own sections

Re-apply any destination-specific section that the overwrite removed (e.g. a pointer to a reference only that profile has), and check for a duplicated block if you patched more than once.

### 7. Validate every copied skill

```python
import os
root = os.path.expanduser('~/.hermes/profiles/<name>/skills/')
for t in targets:
    p = os.path.join(root, t, 'SKILL.md')
    txt = open(p).read() if os.path.exists(p) else ''
    fm = txt.split('---')[1] if txt.startswith('---') else ''
    ok = txt.startswith('---') and 'name:' in fm and 'description:' in fm
    print('OK ' if ok else 'BAD', t)
```

A skill whose frontmatter lacks `name` or `description` does not load into the index, and the failure is silent — the skill is simply absent from `skills_list`.

### 8. Confirm registration

```bash
hermes -p <name> skills list | grep -E '<pattern>'
```

## Propagating a finding into another profile's tree

Copying a whole skill between profiles is one job. The other is landing a
CORRECTION in a profile that already holds its own, older version of the
same skill. The destination's file set, naming, structure and shared
namespaces are its own, and a transplanted source structure collides with
them.

The destination may hold an older version of the skill, no version of it at
all, or no skill that owns the subject. Classify which BEFORE copying
anything — the three cases take different actions, and starting by copying
the source's whole skill tree leaves a pile of files the destination never
asked for.

The procedure differs from the wholesale sync above in seven ways.

1. **Port the finding, not the source's structure.** Copy the canonical
   reference and the supporting scripts, then rewrite the destination's
   own prose IN PLACE. Never overwrite its `SKILL.md` with the source's:
   the destination carries sections and support files the source does not,
   and overwriting silently drops them.
2. **Qualify every cross-link the destination cannot resolve.** A
   reference you port may link to a file that exists only in the source
   tree. Annotate the link as conditional rather than dragging in the
   whole dependency closure for one pointer, and rather than leaving a
   link that resolves to nothing. A byte-identical copy is not a qualified
   copy: re-resolve every pointer in the copied file against the
   destination, INCLUDING the example pointers inside a method reference
   (a method document that illustrates itself with a sibling skill it does
   not own), and mark those as canonical examples that require the owning
   skill to be installed.
3. **Recompute shared namespaces against the destination.** Pattern
   letters, section numbers and triage rows are often shared between a
   skill's `SKILL.md` and its `references/` files — a letter free in the
   source tree may already be taken in the destination. Pick the next
   free letter in the DESTINATION's own series, and check the whole
   destination skill, not just the file being edited. **Compute the
   union, because a reference file's own series can be SHORTER than the
   SKILL.md's:** a destination whose `references/<pattern-file>.md` runs
   A–F while its `SKILL.md` already uses A–H will hand you a colliding
   "next free" letter if you read only the file you are about to edit.
   The letter is a destination-local label, not part of the finding: the
   same logical pattern legitimately lands under different letters in
   different profiles, so a letter is never carried across with the
   content and never quoted as if it identified the rule.
4. **Check the destination's own claims, not just the source's.** A stale
   copy can carry a rule that is not merely outdated but actively wrong,
   and the source may never have stated it at all. Sweep the destination
   for the affected CONCEPT before porting anything.
5. **Match the destination's skill inventory, not the source's names.** The
   source tree's counterpart may not exist under the same name, or at all.
   Inventory the destination's skills by the JOB each does before writing
   a pointer: a source skill named `macos-disk-reclaim` may be
   `macos-disk-space` in the destination, and a source skill with no
   destination counterpart (`hermes-version-verification`) may exist there
   only under `.archive/`, where it is not loadable by name. Point at the
   destination's real name, and where the counterpart is absent or
   archived, say so in the report instead of pointing at a skill that
   does not exist there. Read each candidate's OWN scope statement before
   filing content in it: a skill whose scope excludes this case (e.g. one
   limited to in-repo skills, not personal ones) is not the home for it
   however well its title matches. A scope mismatch is a gap to report,
   not a bin to fill.
6. **A destination sibling may need the finding WITHOUT the source's
   supporting file.** When the counterpart that carries the warning has no
   local copy of the canonical reference, the warning must be
   self-contained enough to stand alone, and its pointer must name the
   skill that does hold the reference.
7. **Zero affected claims in the destination is a CASE, not an all-clear.**
   A sweep that finds no instance of the refuted claim means there is
   nothing to patch — it does not mean the destination is safe, because a
   future session there starts from nothing and can rebuild the refuted
   conclusion on its own. So port the canonical reference into the
   destination's owner-of-subject skill when one exists. If the
   destination has NO skill owning that subject, do NOT create one:
   inventing a skill introduces a subject the profile deliberately does
   not have. Land the class-level METHOD — how to find, classify and
   propagate this class of finding — in the destination's owner of that
   method, and report the subject gap so the user can decide.
8. **A destination that LACKS the method's tool needs the tool installed,
   at the destination's own host path.** Some methods ship a checker
   script, and a profile that never received the method has neither the
   checker nor the reference. Find the destination's owner of the METHOD
   — not the source's directory path, which may not exist there — and
   install the canonical checker and reference into it, preserving the
   destination's existing `references/` and `templates/` beside them. A
   profile with no owner of the method at all gets the gap reported
   rather than a new skill invented. Installing the checker is also what
   makes the destination AUDITABLE: until it holds one, "no defects
   found" there means "never looked", and the copy's matcher differences
   make its output incomparable with the source's.

   **Install the SAME canonical bytes everywhere, then verify by HASH —
   do not patch each destination's copy in place.** Two installed copies
   can both execute and both pass their own self-test, and they still
   classify the estate differently, so a profile holding a divergent copy
   is UNCHECKED rather than clean. Copy the canonical file verbatim, then
   compare the digest of every installed copy against the canonical one;
   a copy that differs is a defect to REPLACE, not a file to edit —
   editing each copy separately reproduces exactly the split the
   canonical install was meant to remove. Report the digest comparison
   as part of the install, not as an afterthought.

   **The destination's host path may not exist yet.** A destination that
   never received the method may have no `scripts/` and no `references/`
   directory under the host skill at all. Create them, and remember the
   host skill's own `SKILL.md` may need a routing row added so a future
   session knows the checker is there — an installed tool nobody is
   pointed at is an installed tool nobody runs.

Before editing, back up the destination files and compare after: a
marker/fence imbalance may predate your edit. Diff against the backup to
separate pre-existing damage from damage you introduced, then fix the
pre-existing imbalance too — an unmatched fence silently swallows the
section after it.

After porting, run the ported scripts FROM the destination directory: a
script that assumes its own skill's layout passes in the source tree and
fails in the destination.

The verification battery is PER DESTINATION and must PASS before that
destination is reported as done: balanced fences, resolving links,
parseable frontmatter, unique heading letters, and each ported script
executed from that destination's own directory. "The files were copied" is
not a verification result. When several destinations are in flight, finish
one destination's battery before starting the next — a run cut off part-way
should leave completed destinations verified, not every destination
half-copied and unverified.

Run it rather than re-typing it: `scripts/verify-skill-propagation.py
--profile <name> --skill <path>` checks balanced fences, the heading an
unclosed fence swallows, SKILL.md frontmatter, owner-aware cross-skill links
and duplicate `##` headings, and `--self-test` proves the checker's own
decisions. Then execute each ported script from that destination's own
directory — the script battery does not replace that run.

## Merging divergent generations of one skill across profiles

A third job sits beside the wholesale sync and the correction landing: the
same skill exists at DIFFERENT generations in different profiles, and the
task is to make it live everywhere in one agreed form. Each generation may
hold NON-OVERLAPPING VALID CONTRIBUTIONS, so neither overwriting the other
nor picking one generation is correct — the result is a MERGE, and the
merged artifact is then installed as identical bytes in every target
profile.

Classify the target trees before touching any of them. A target may hold (a)
a live copy of a DIFFERENT generation, (b) a live copy of the SAME
generation, (c) NO live copy but a DORMANT ARCHIVED copy whose frontmatter
`name:` is the identity the live install needs, or (d) no copy at all. Case
(c) needs an archive rename — see `archive-restore-collision.md` — and the
rename must come AFTER the live install, for the reason that file gives.

**Merge by UNION OF CONTRIBUTIONS, not by recency.** Do not pick the newest
generation and copy it over the others. Diff the generations line-by-line
and classify every line as present-in-all, unique-to-one, or
modified-from-a-shared-base; the union is the merge target. A line the
SHARED upstream baseline has but the richest generation dropped is a
REGRESSION to restore, not a difference to keep — so establish the baseline
from the canonical upstream source when one exists (for an in-repo skill,
the repo tree and the shipped payload copy are that authority) rather than
assuming the largest file is the most complete.

**"The baseline has it, the generation dropped it" is a REGRESSION only when
the generation's version is semantically ABSENT.** Test by MEANING, not by
substring: one generation's bullet can be a strict PREFIX of the baseline's,
so a substring match reports the content present while the clause the
baseline added is gone. And a restored baseline line must still be TRUE in
the merged scope — a baseline `related_skills` entry that resolves in the
repo but in no profile tree comes back as a dead name, so restoring it
verbatim reintroduces the very defect the merge was fixing.

**A merged skill that must be byte-identical across profiles has to be
PROFILE-NEUTRAL.** Byte-identical is a real requirement — it is what makes
a digest comparison prove the estate is consistent — and it is only
achievable if the merged content contains nothing true in one profile and
false in another. Two places break it:

- `related_skills` — an entry must resolve to a skill LIVE in EVERY target
  profile. The upstream value often resolves in-repo while being dead in
  every profile tree, and a generation's local value may be live in two
  profiles and archived-only in the third. When no single existing value
  resolves everywhere, an EMPTY list is correct — and the merge report says
  why, so the next session does not "repair" it back to a dead name.
- PROSE POINTERS — a merged line that says "load the `X` skill" is a broken
  instruction in any profile where `X` is archived-only. Rewrite it into a
  profile-neutral form (operational guidance, or a pointer to a file the
  merged package itself ships) instead of keeping it and hoping the
  profiles match.

  **BYTE-IDENTITY GOVERNS WHICH RESOLUTION IS ADMISSIBLE — the
  per-profile rule applies only where the file itself differs.** "Resolve
  the repair per profile" and "a merged package must be profile-neutral"
  are not in tension once you look at what is being edited. If the package
  is byte-identical across the target profiles, ONE file serves all of
  them, so the only admissible edit is one that is correct in EVERY
  profile — and the set of replacements collapses to the INTERSECTION of
  the profiles' live inventories. A skill live in two profiles and absent
  from the third therefore forces an EMPTY replacement in all of them,
  even though it would have been a valid repoint in the two that have
  it. Where the target package is NOT byte-identical (one profile already
  carries a divergent copy, e.g. an emptied `related_skills` list), the
  per-profile rule does apply — but resolve the divergence by deciding
  which shape the package should have, not by letting each profile keep
  whatever it happened to hold. **When the profiles disagree about a
  package's own metadata, the disagreement is itself the finding: it
  proves the file was edited in one profile and never propagated.**
  **The dead-name universe for a prose pointer is WIDER than "live in one
  profile but not the others."** A pointer can name a skill that exists
  under NO live name — upstream renamed it, so the estate now calls it
  something else — and that pointer is invisible to a sweep built from the
  per-profile name sets alone. Build the dead set from every source a
  pointer could carry: live-in-some-but-not-all, upstream names that are
  not live, and names that resolve nowhere at all; then check each
  pointer's literal token against the LIVE inventory. **Scope the sweep to
  the sections that actually carry pointers** (`## Complementary Skills`,
  `## See Also`, `## Related Skills`): a whole-package scan for bold tokens
  flags every METHOD name in the package as a false positive, and the false
  positives bury the one real break. **Where upstream RENAMED the target,
  REPOINT to the live name rather than deleting the line** — the line's
  advice is still true of the live skill, and dropping it loses the
  cross-reference. Record the old→new name pair so the next editor does
  not "restore" the upstream name.

**Merge the SUPPORTING FILES, not just `SKILL.md`.** A generation's unique
`references/` and `scripts/` carry the depth its extra prose points at.
Take the union of the file sets; when two generations ship the same
filename with different content, keep the one whose SCOPE covers the merged
target set and record the divergence — a divergent copy of a canonical
reference is unchecked, not clean. **A support file whose CONTENT names
profiles must be RE-DERIVED for the merged scope, not copied from the
richest generation.** Some shared references enumerate per-profile facts —
archive roots, profile paths, the set of profiles a repair covers — and the
variant that lists the most profiles is still wrong for the profiles it
omits, because the merged package is installed everywhere. Rebuild that file
against the merged target set so every target profile is covered; a variant
scoped to a different install is not "more complete", it is scoped to a
different install. A prose pointer naming a SIBLING skill's
`scripts/<file>.py` that the merged package does not ship is a broken
pointer in EVERY profile: copy the script into the package and repoint the
prose at the local path.

**Install the merged artifact as IDENTICAL BYTES and verify by DIGEST.**
Build it once, write it once, then compare a digest of every installed copy
against the canonical merged bytes — the same rule the correction path uses
for a method reference, extended to a merged `SKILL.md`. A copy that
differs is a defect to REPLACE, not a file to edit in place.

**Once the merged file set and the exact edits are decided, REACH THE WRITE
— persist the plan and apply it.** A merge's design phase is unbounded in
both directions: the three-way diff, the per-profile live inventories, the
archive roots, the metadata records, the pointer resolution. Once the plan
is decided, further read-only probes are re-deciding a decision, not
verifying it — and verification belongs AFTER the write. Persist the plan to
disk as a manifest (the target file set, and for each edited file the exact
old text and the exact new text) and apply from that manifest. A plan that
lives only in the transcript is re-derived on every restart and never lands;
re-reading the same metadata files to "confirm" a settled decision spends
the budget the write needed.

## Adjudicating a tree that is ALREADY in sync

A repeated request — "do the same for skill X" — often lands on a skill whose
copies are ALREADY byte-identical in every target profile. The remaining work
is then an ADJUDICATION: decide whether the installed tree should change at
all, and change only what the audit supports. No archive rename, no
provenance record and no suppression entry are warranted unless a specific
defect requires them; report "no change needed" with the proof rather than
manufacturing a mutation.

**The baseline has THREE cases, and one file can hold two of them at once.**
Judge each candidate line individually:

- **local has content upstream dropped** → restore upstream's line; it is a
  regression to undo.
- **local carries upstream's boilerplate VERBATIM and upstream has since
  SWEPT that wording** → take upstream's wording for that class. A standards
  sweep (marketing-word removal, boilerplate rewrites) leaves the local copy
  holding text upstream has already deleted, so restoring it verbatim
  re-imports the defect.
- **local has a genuine local ENHANCEMENT** (a chunked reference set
  replacing a monolith, a corrected index, a subset contract) → keep it
  byte-for-byte.

A file-level verdict — "upstream is newer" or "local is richer" — is the
wrong granularity, because the same `SKILL.md` routinely holds the second and
third cases simultaneously. Diff the bodies, then classify per line.

**Audit scope = edit scope.** Before reading a whole package, its upstream
history and the sync/curator code paths, fix the candidate edit set: every
line you might change, and nothing else. For each candidate the evidence
needed is the current text of the file (one read), the upstream counterpart
(one diff), and whether the package still loads (one check). A read that
cannot change a decision consumes the budget the write needs.

**Prefer the packaged checkers over hand-rolled probes.** The estate
questions already have scripts: `scripts/audit-skill-frontmatter.py` (one
pass over a tree: description length, shape and marketing wording,
`related_skills` shape plus whether every entry is live in EVERY target
profile and resolvable in-repo, and `platforms` against the platform evidence
in the package body — pass one `--root` per profile, since an entry that is
archived-only in one profile is dead there), `scripts/verify-skill-propagation.py` (fences,
frontmatter, owner-aware cross-skill links, duplicate headings),
`scripts/check-skill-name-collisions.py --self-test` followed by the same
script against the tree (the loader's own resolution, including the legacy
flat `<name>.md` form a `SKILL.md` census cannot see), and
`scripts/probe-archived-skill-references.py` — run it AFTER installing,
because the pre-install scan cannot see a pointer that only becomes live when
the package lands. When a needed check has no packaged checker, write it into this package's `scripts/` and prove it with `--self-test` rather than leaving it in scratch, where the next session cannot reuse it. `scripts/diff-installed-vs-upstream.py` does the upstream side of a reconciliation: it resolves an installed skill's upstream path by FRONTMATTER NAME, tries a candidate revision and then a drop commit's parent, and reports the file-set delta plus a bounded per-file diff — so the estate's upstream evidence is one on-disk artifact instead of a dozen ad-hoc probes.

**The remaining loader assertions.** A package passes when the REAL loader
resolves it in every target profile: the body is non-empty after frontmatter,
every `references/` file named by the frontmatter and body resolves, every
supporting file is under BOTH the char cap and the byte cap, and the
profile's own `skill_view("<name>")` reports it available. Assert a non-zero CHECKED count in each loop — an empty glob yields a PASS that tested nothing.

**A hand-written checker's threshold must EQUAL the loader's own cap, or it manufactures failures the loader does not have.** When your own verification script applies a byte threshold stricter than the loader's real limit, its warnings are findings about YOUR script, not about the estate — and they arrive multiplied by the number of profiles, which makes a non-defect look like a widespread regression. DERIVE the limit from the loader's own constants rather than typing a number, so the check cannot drift when the loader's limit changes; if the constants are not exposed, read them out of the loader source instead of guessing. Before attributing an over-cap file to your own edit, compare it against the PRE-EDIT bytes: a reference file inherited wholesale from upstream at its upstream size is a pre-existing condition, and reporting it as something your edit introduced misdescribes the change.

**The estate has TWO different caps, and a checker that applies one threshold to both manufactures failures.** `SKILL.md` content is bounded by `MAX_SKILL_CONTENT_CHARS` (100,000 CHARACTERS), while a SUPPORTING file is bounded by `MAX_SKILL_FILE_BYTES` (1 MiB BYTES). These are different units on different objects, so a single hand-typed number cannot check both: applying a 100,000-BYTE threshold to supporting files flags files that are perfectly legal (a 121 KB reference file is under the 1 MiB byte cap), and applying a 100,000-character threshold to a `SKILL.md` measures the wrong thing entirely. Read BOTH constants out of the loader's source and apply each to its own object — the char cap to `SKILL.md`, the byte cap to every supporting file. A checker that reports "cap failures" for files the loader serves without complaint is a checker bug, and because the sweep runs per profile, its invented failures arrive multiplied by the profile count and read as a widespread regression.

**A pointer in a prose section is a DIFFERENT defect class from a pointer in the frontmatter, and each needs its own sweep.** The frontmatter `related_skills` list and the prose pointer sections (`## Complementary Skills`, `## See Also`, `## Related Skills`) are separate surfaces: a package can have a clean metadata list and a broken prose pointer, so auditing only the frontmatter leaves the prose break live. Sweep each surface with its own checker and its own scope — the metadata audit resolves each entry against the profile tree, while the prose sweep must be SCOPED to the pointer sections, because a whole-package scan for bold tokens flags every method name, parameter name and product name as a false positive and the false positives bury the one real break. **The dead-name universe is wider than "live in one profile but not the others"**: a pointer can name a skill that resolves to NOTHING anywhere, because upstream renamed it and the estate now calls it something else, and that break is invisible to a sweep built from the per-profile name sets alone. **Where upstream renamed the target, REPOINT to the live name rather than deleting the line** — the line's advice is still true of the skill under its new name, and removing it loses a working cross-reference. Record the old→new name pair in the change note so the next editor does not "restore" the upstream name.

**A locally-modified OPTIONAL-tier package is protected by its own
divergence — do not add suppression metadata for it.** Optional provenance is
backfilled only for trees whose bytes match the source, so a deliberately
modified optional tree carries no official provenance; the install path skips
a same-named local skill whose bytes differ, and an explicit restore moves the
destination aside to a `.bak` sibling instead of deleting it. Re-read those
paths in the current code before relying on them — the invariant to look for
is that divergence is exactly what makes a local edit survive.

**Curator archival is OPT-IN, and a missing usage record is not a risk
signal.** Automatic transitions touch only curator-managed records — the flag
is `created_by == "agent"` or `agent_created` — so a skill whose record
carries neither is never auto-archived, however long it sits unused, and
never needs a suppression entry to stay alive. Read the record's flag before
adding suppression metadata to protect a skill from the curator.

## Reconciling an installed tree against UPSTREAM generations

A third axis sits beside the profile-to-profile sync and the adjudication: the installed tree can agree across every profile and still sit at an OLDER upstream generation than the canonical source. Deciding whether to reconcile it, and reconciling what, needs the upstream provenance first — the installed copy's own bytes say nothing about which upstream revision it came from.

**"No copy at HEAD" does NOT mean "no upstream source" — a later commit may have DROPPED the skill.** Upstream removes optional packages whose subject an official source now covers, and the drop commit deletes the package outright. The source is still recoverable at that commit's PARENT (`<drop>^`), which holds the last upstream generation of the skill. Find the drop commit in the history, read the parent's copy, and classify the skill as "dropped at commit X, parent recoverable" rather than as local-only. Skipping this skips the upstream comparison entirely and loses every fix upstream made before the drop — and it MISCOUNTS the estate, because each such skill wrongly joins the "no upstream source" bucket.

**Resolve upstream paths by FRONTMATTER NAME, not by directory path.** Upstream renames a skill's directory and its `name:`, and the two renames do not always track each other; the installed tree may carry a third naming again. Build the path map by listing every `*/SKILL.md` in the upstream tree and reading each file's `name:` field, then match the installed name against that map. Guessing a path from the installed directory name resolves nothing for the renamed skills.

**`git show <rev>:<path>` returns EMPTY for a path that does not exist at that revision — it does not raise.** An empty read is indistinguishable from an empty file unless you assert on it, so treat a zero-length upstream read as "path not found at this revision" and re-resolve before concluding anything about that file's content. Frontmatter that came back empty was never read.

**Date the installed generation by BODY EQUALITY against older upstream revisions.** For each candidate file, test whether the installed body equals the body of some EARLIER upstream revision. Equal ⇒ the installed copy is a STALE UPSTREAM REVISION, and reconciling it against upstream's current bytes is a REPLACEMENT, not a merge: upstream's newer revision is the same document, corrected. Not equal ⇒ the installed copy carries a GENUINE LOCAL EDIT, and upstream's bytes must be MERGED into it rather than laid over it, because overwriting destroys the local contribution. A tree where nearly every body matches an older upstream revision is a STALE estate, not a locally-authored one — and the verdict is per file, because one package routinely holds both kinds at once (the three-case baseline classification above still applies to the lines inside each file).

**A differing region is ADDITIVE or CONTRADICTORY, and the distinction decides which side wins.** "Upstream changed this file" does not tell you whether to take upstream's version or keep the installed one, and a file-level verdict — "upstream is newer", "local is richer" — cannot decide it, because one file routinely holds both kinds of region at once. Classify each differing region:
  - **ADDITIVE** — upstream adds content the installed copy lacks: a corrected API call, a security fix, a shebang correction, a path change. Take upstream's text; the installed copy simply predates the fix.
  - **CONTRADICTORY** — upstream's region disagrees with the installed one about the same fact: a different API, a different command line, a different platform instruction, a different recommended default. Neither side wins by recency. Resolve the contradiction against the authority that governs the subject — the API that actually exists at the stated version, the platform the installed tree's own content documents — and when the two sides govern DIFFERENT subjects, keep both.

**Taking upstream's SCRIPT is a swap, and a swap is VERIFIED by a DIFFERENTIAL test, not assumed equivalent.** When the region you take is a script, "upstream is newer" does not mean the two copies behave the same — the installed copy can be a BROKEN local variant that upstream has since fixed, so the swap silently REPAIRS a defect instead of changing behaviour. A failure-set comparison alone cannot separate the two cases: a copy that CRASHES on every input and one that fails on only some inputs both report "a non-zero exit", and the crash reads as a difference the swap introduced. Run BOTH copies over the SAME fixtures — one case that must PASS and the defect cases each copy is supposed to catch — and compare exit codes AND verdict text. The case that must PASS proves the new copy works; the cases that must FAIL prove it still detects; and a case on which the OLD copy CRASHES is the proof that the swap was an UPGRADE rather than a regression. Expect that crash to land on exactly the fixtures that reach the stage the script crashed at, and on none of the ones that fail earlier — a copy whose every failure is reported before the stage it crashes in was never exercised on that path at all, which is why the crash went unnoticed.

**Direction claims must be MEASURED, not assumed.** A plan that says "upstream's file is smaller, so it is a subset" or "this package has no upstream source" is a HYPOTHESIS until re-measured, and it is wrong often enough to matter: a package labelled local-only routinely turns out to have been dropped upstream and recoverable at the drop commit's parent, and a file labelled "upstream is a subset" routinely turns out to be LARGER on disk than the installed copy. Compute the revision list and the line counts from the trees themselves, and treat every inherited direction claim as unverified until that computation has been redone against the current bytes — including the ones your own earlier probe produced. A probe that slices a repo-relative path by an off-by-one prefix length compares against a path that does not exist and reports the DIRECTION INVERTED, so assert the sliced path exists before trusting the comparison, and re-measure byte and line counts on the files themselves rather than on a derived path.

**A larger file is not automatically a SUPERSET — size ordering is not containment.** Upstream can be larger overall while having DELETED lines the local copy carried, replacing them with more content; the local-only lines then read as a local enhancement when they are in fact the defect upstream fixed. Prove the superset claim by ACCOUNTING for every LOCAL-ONLY line: each must be either a local enhancement worth preserving or a defect upstream replaced. An unaccounted local-only line means the adoption silently drops content, and the byte counts never showed it.

**A diff's OPCODE POLARITY is the direction of the content, and it inverts silently.** Diffing (installed side FIRST, upstream side second), a `delete` opcode means the INSTALLED side holds lines the upstream side lacks, and an `insert` opcode means the upstream side holds lines the installed side lacks. Read backwards, an upstream-only passage looks like a local gap — and the "port" then writes upstream's own text back to upstream, a no-op that reads like work. An EMPTY hunk is the tell that the polarity has been inverted.

**An MTIME is not a generation, so it cannot adjudicate direction.** A file can be rewritten today and still hold a generation from months ago; a copy written yesterday can hold text upstream added last week. The decisive test for "which side is ahead" is the STRICT-SUPERSET check: the candidate is a genuine upstream gap only when the installed side contains upstream's text PLUS insertions, with no `replace` opcode anywhere in the file. A `replace` means the two sides are DIFFERENT GENERATIONS, and the resolution is per line, not per file — a file-level "copy the newer one" verdict is not available to you.

**Body equality answers "is this the installed copy's LINEAGE?", NOT "does it satisfy the standard?"** A package can be byte-identical to upstream and still be a valid mutation target, because upstream itself predates the house standard: a description over the character limit, a `platforms:` list that gates the package's own guidance off on the platform it documents, a `related_skills` list in the wrong shape, or entries pointing at names the shipped tree cannot resolve. Adjudicate per FIELD, not per file — for each frontmatter field decide independently whether to keep the installed value, take upstream's, or set what the standard and the installed content require. A package whose every file matches upstream can still need edits.

**When upstream was DROPPED, the drop commit's PARENT is the content baseline — but the standards sweep may be a DIFFERENT revision.** A package can collect two independent upstream changes before it is dropped: a boilerplate/description sweep and any content correction, each landing in its own commit. The drop's parent is the last generation the upstream tree held and is the right baseline for CONTENT comparison; but if the installed body matches an EARLIER revision, that revision is where the installed wording came from and the drop's parent already carries wording the installed copy lacks. Date the installed body against the drop parent AND against the sweep commit, and take each text class from the revision the installed copy's lineage actually matches.

**A scripted frontmatter edit must not anchor on an OPTIONAL field.** Upstream frontmatter is not uniform: `tags:` is absent from some packages, `metadata.hermes` from others, and a file need not open with `---` at byte zero. An insertion routine that finds the `tags:` line to place `related_skills:` beside fails on the packages that lack it, and the failure presents as a parse bug rather than a missing anchor. Anchor on a field the target is guaranteed to carry, assert the anchor is present before building the new text, and let the file's own shape decide the insertion point.

**Compute the estate's upstream baselines AND diffs in ONE bounded pass, written to disk.** Probing twenty packages one at a time costs twenty round trips and re-resolves the same upstream tree each time. One pass that resolves each package's upstream path by frontmatter name, tries the candidate revisions, diffs every file pair, and writes the report to a file turns the estate's evidence into a single artifact that survives compaction and can be read back in slices.

**Once the baselines and diffs are ON DISK, the next action is a WRITE.** Every further probe re-decides a settled decision, and the budget it buys is the budget the write needed. Sequence: resolve baselines for every package → compute the per-file diffs → write package one (backup → guarded edit → ledger → loader verify) → then package two. A question that only affects package seven is answered when package seven is reached, or not at all.

**Keep the INSTALLED identity when upstream renamed the skill.** An upstream rename does not travel with the content: the installed skill keeps its own `name:` and its own directory, because that identity is what the loader's index, the other skills' `related_skills` entries and the ledger key on. Take upstream's BODY under the installed identity; take upstream's `name:` line only when the installed tree is itself being renamed as a separate, explicit step.

**Adopting upstream's CONTENT inherits its defects too — a broken pointer in upstream's body is a broken pointer in yours.** Upstream's `related_skills` is written against upstream's tree. After an adoption, every entry must still resolve in the tree you ship into AND in every target profile: an entry naming a skill upstream has since dropped is dead in your tree even though the name still resolves in every profile, and an entry upstream added may be live in the repo but archived-only in a target profile. Filter the ADOPTED list against the same intersection you would have built yourself, and record the entries you removed. The same applies to upstream's PROSE: before taking an upstream body, resolve every file and script path it names against the package you are about to ship. Upstream routinely points at a script that lives in a DIFFERENT package, or at a script its own tree never shipped — adopting that body imports a pointer that resolves nowhere in any target profile. Resolve each path upstream names and either ship the file or keep the installed wording; a pointer the source itself cannot resolve is a defect, not a baseline.

**Record one ledger entry per mutated profile.** The profile-scoped ledger stores a per-file manifest (`path` + `sha256`) for the before and after states and computes the delta itself, so pass the FULL manifests of the package you touched rather than a pre-computed diff — and write one entry per profile, since each profile has its own ledger and an entry in one does not cover another. Read the returned entry id back and quote it in the report: that id is the handle a later session uses to find the change.

**Interleave the write with the evidence, item by item.** When a task covers many independent packages, each item's evidence → edit → ledger → verify sequence must COMPLETE before the next item's evidence begins. Batching all the evidence first and all the writes afterwards means a budget cutoff delivers nothing: an unwritten plan is worth nothing, and the verified items are only the ones already written. Persist the plan to disk (the target file set and, per edited file, the exact old and new text) so a cutoff leaves a resumable manifest rather than a transcript. This is the ORDERING companion to the "reach the write" rule above, which forbids re-deciding a settled decision.

## Refreshing an installed package onto a NEWER upstream generation

Refreshing a package to a newer upstream release is not a copy and not a
merge — it is a UNION in which upstream wins the shared names, plus a
routing step nothing else in this file covers.

1. **Upstream's same-name files REPLACE the local copies.** They are the
   newer generation.
2. **Upstream's missing files are ADDED.** A reference upstream now ships
   and the estate never had is part of the refresh.
3. **The local-only files are KEPT.** A local-only reference is curated
   knowledge, not a stale copy, and deleting it destroys content.
4. **The local-only references are RE-ROUTED.** Adopting upstream's body
   removes the pointers that made those files reachable, so every one of
   them needs a route in the refreshed body — otherwise the file survives on
   disk with nothing pointing at it.

**Pick the refresh SOURCE deliberately: it is the newest upstream generation
AVAILABLE, which may be a branch you have already pushed to rather than
`origin/main`'s tip.** A branch carrying your own port sits on top of the
upstream base you branched from, so it is a candidate source — but only if
upstream has not moved that package since. Diff the package between the
branch's base and `origin/main`'s tip first: if the package is unchanged
there, the branch's copy IS the current upstream generation plus your port
(the best available source, and it keeps the lessons you just landed); if
upstream DID change the package, refresh from the tip and re-apply your
port's lessons onto it. Taking the tip alone silently drops the port;
taking the branch alone ships a stale upstream generation.

**Route EVERY local-only reference, not only the ones the old body
mentioned.** A pointer in the old body can itself be malformed — a stray
pipe truncating the path — so a route table built from the old body's
mentions silently drops a curated file. Enumerate the local-only
`references/` files and route each one.

**Take the route LABEL from the file's OWN first heading.** A label derived
from the sentence that happened to mention the file is a sentence fragment,
and a label containing a pipe breaks the markdown table it sits in. Read the
file's first heading, strip any pipe from it, and assert the resulting row
has the expected number of cells.

**Re-derive the adopted frontmatter PER FIELD, and treat an ARCHIVED-ONLY
name as dead.** The archive root is a DOT-DIRECTORY (`.archive/`), so a
liveness filter written for `archive/` misses it and reports an archived
skill as live — which is how an upstream `related_skills` entry that
resolves in no profile survives the adoption. Filter the archive path
exactly, and drop the entries that are archived-only everywhere.

**A refresh is NOT writer output — re-base the watcher's baseline after
it.** A deliberate estate-wide change moves every profile's bytes at once, so
a watcher that diffs against its baseline sees the whole package as a
writer contribution and re-propagates it. Re-base the baseline to the
refreshed estate, and record the refresh as an ADJUDICATION with its reason
rather than as a pending port.

## Applying and recording an estate-wide edit from ONE standalone script

A sweep that touches many packages in several profiles runs best as a single script with a `plan` mode, an `apply` mode, and a separate ledger step — because the assertions that make the edit safe must run against the same bytes the write lands on. The mechanics of that script are durable, and each has a way of failing silently.

**Run it under Hermes' own interpreter, with the managed venv on `sys.path`.** The loader and the ledger live in the app payload (`<app>/Contents/Resources/agent-payload/hermes-agent/tools/`), but that tree's imports resolve against the Hermes-managed venv (`~/.hermes/installs/*/environments/*/venv/lib/python*/site-packages`). Under a system interpreter the import fails or the first use fails, and the error reads as a missing dependency rather than a wrong interpreter. The working recipe: use the bundled Python under the payload's `tools/` directory, put BOTH the payload root and the `hermes-agent/` directory on `sys.path`, and append every matching venv `site-packages` path. The bundled interpreter is also newer than the system one — a module importing `datetime.UTC` needs 3.11+ — so the system `python3` fails on a stdlib symbol before it ever reaches the payload.

**The payload import can HANG instead of failing, and a hang in a tool cell kills the cell, not just the call.** A long-running cell that imports the payload's modules may sit until the cell's hard timeout expires, taking the session kernel and the results with it — and the run reports NOTHING rather than a zero, so it cannot be carried forward as a result. Drive these scripts through `terminal` with the checkout's own managed environment (`~/.hermes/hermes-agent/.venv/bin/python`), where the payload root and the venv `site-packages` resolve immediately; the same import that hangs in-cell resolves in well under a second there. **Route the interpreter choice to the script, not to the cell that happens to be running it** — a script that must import the payload is a `terminal` script.

**A ledger append that returns `None` wrote NOTHING.** The append helper swallows its own exceptions and logs "mutation unaffected", so a script that writes the files and then appends entries can complete with ZERO entries recorded while still reporting success. Treat the returned id as the result: assert it is not `None`, and assert the profile's ledger file actually grew. The ledger records what happened — it does not cause it.

**Rebuild the plan from the BACKUP when a post-write step fails.** If the write succeeded and a later step (the ledger) failed, re-running the plan against the LIVE files is wrong: those files now hold the NEW bytes, so the plan's old-text anchors no longer exist and the edit cannot be re-derived. The backup holds the pre-edit bytes of every touched file — rebuild the plan from the backup copies, so the recorded before-state is the real before-state, and take the after-state from the live tree.

**A defect found AFTER the apply is its OWN backup-and-ledger cycle, and its backup holds the POST-apply bytes.** The rollback target for a repair is the state the apply produced, not the pre-apply state — so take the repair's backup from the live tree AFTER the apply, and give the repair its own ledger entries per profile, describing what the REPAIR changed rather than repeating the apply's entries. Backing up the pre-apply bytes would roll the repair back past the apply, and a ledger that repeats the apply's manifest hides the repair entirely.

**Make the backup copy PER FILE and idempotent — a directory-level existence guard silently skips it.** `if not backup_dir.exists(): copy(...)` looks idempotent and is not: a previous run that failed after creating the directory leaves it present but EMPTY, so the guard skips the copy, the write proceeds, and there is no backup to roll back to. Copy per file, and when the target already exists ASSERT it equals the live bytes rather than overwriting silently — a mismatch means the backup is stale, and continuing would overwrite the one good copy.

**The loader's programmatic view returns a JSON STRING.** `tools.skills_tool.skill_view(name)` hands back a serialized document, not a dict — parse it before reading `readiness_status`, `linked_files`, or the body. The ledger path helper follows `HERMES_HOME` live, so one process can sweep every profile; the skills module carries import-time profile constants, so re-import it after switching.

**Sweep the loader profile by profile with a FRESH IMPORT each time.** The skills module binds the profile's paths at import time, so one process that imported it against the first profile will keep resolving that profile's tree for every later call — a sweep that reports every profile green while reading only the first one. Set the profile's environment, re-import the module, then call.

**Sweep the loader over the skills the edit TOUCHED, not the whole estate.** The point of the loader check is to prove the packages you edited still load. Sweeping every installed skill turns one package's problem into a report you then have to triage by hand, and it buries the one result you need.

**Mirror a repository checker's EXEMPTION rules exactly, or your validator disagrees with it.** A marker's opt-out usually covers more than its own line: the repo's literal `/tmp` scanner exempts a hit when the `no-tmp: ok` marker sits on that line OR on the line directly above, and the marker's own text may contain the very token being flagged. A validator honouring only the same-line case reports a false violation on a file the repo checker passes. Read the checker's exemption logic and mirror it instead of re-deriving it from the marker phrase.

**A later guarded pass that EXPANDS an existing mutation UPDATES that record; it does not append a second one.** When a second pass finds more defects in files an earlier record already covers, the earlier record's `after` hashes describe a state that never existed on disk, and appending a second record leaves the ledger asserting two mutually exclusive after-states for the same path. Update the existing record in place — `before` stays the original pre-mutation bytes, `after` becomes the final live bytes — so one record still describes one mutation end to end, and re-verify it against the live tree afterwards.

**Assert the plan's OWN bytes against what landed.** After the write, compare every file the plan touched, in every profile, against the bytes the plan computed — not against a recomputed expectation — and confirm the backup still holds the pre-edit bytes for each of them. A file count, a diff line count, or a "wrote successfully" line proves nothing about WHICH content landed.

**Do not pipe a verification command through `tail`/`head` — it hides the exit status.** The pipeline's status is the LAST command's, so a run that failed still exits 0 and the failure is invisible while the truncated output shows only the tail. Redirect the full output to a file, capture `$?` immediately, and read the file in slices.

**A diff's opcode polarity is the direction of the content, and it inverts silently.** With the installed side first, a `delete` opcode means the install holds the passage; read backwards, the "port" writes upstream's own text back to upstream. An empty hunk is the tell.

**An mtime is not a generation.** A file rewritten today can hold a generation from months ago, so mtime cannot adjudicate direction — the strict-superset test does.

## Sweeping the estate without manufacturing failures

A loader sweep answers one question per package per profile: does the LOADER resolve it? Three things about a multi-profile estate look like defects to that question, and one environment variable can manufacture a defect that is not there at all. **When a sweep returns the SAME failure for every package, suspect the SWEEP before the estate** — the interpreter, the environment and the scope are three inputs that fail uniformly, while a real defect is usually local to the packages it touches. Get the traceback instead of theorising: patch a COPY of the checker to print it, because the failure text names the mechanism only when read as a symptom (`unsupported operand type(s) for |: 'type' and 'type'` is a Python-version symptom, not a loader defect).

- **Sweep ONE profile at a time.** `check-skill-loader-readiness.py` accepts several `--profile` flags at once, and a cross-profile sweep then reports a package that lives in only one profile as `package missing in this profile`, and a package with profile-local content as `DIVERGENT`. Both are properties of the estate, not loader defects, so neither may be counted as a failure. Sweep each profile separately — every package must load in the profile it lives in — and compare across profiles as a BYTE comparison, which is a different question from "does the loader resolve it".
- **`readiness_status='setup_needed'` is not a loader failure.** It means the package LOADED and declares `prerequisites:` whose environment is not configured yet (`env_vars: [LINEAR_API_KEY]`). Count those packages separately from the packages that failed to load: they need a setup step, not a repair.
- **Strip `PYTHONPATH` from every child process.** A stale `PYTHONPATH` — a checkout's `activate` script leaves one, pointing at its own tree and at another interpreter's `site-packages` — makes the loader import a `pydantic_core` built for a different Python, and one package then reports `skill_view raised: cannot import name 'ArgsKwargs'`. The estate is measured from a clean environment: a shell variable is not part of the estate. The same applies to the interpreter you launch the sweep with.
- **The loader tree needs Python 3.11+** (`datetime.UTC`, PEP 604 unions such as `str | Path | None`), so under 3.9 EVERY package reports `loader import failed: unsupported operand type(s) for |: 'type' and 'type'` — a false verdict for the whole estate, arriving multiplied by the package count.

**A guard that returns before doing anything is not a guard — prove it by BEHAVIOUR.** A self-protection routine whose body is unreachable (an early `return` left in place) reads as protection in the prose around it while protecting nothing, and the failure it was written for then arrives at full size. A version gate that reads only the MAJOR version is the same defect in a different shape: `version_info[0] >= 3` accepts a 3.9 interpreter, whose stdlib lacks `datetime.UTC` and whose runtime cannot evaluate PEP 604 unions, so the re-exec it performs lands on an interpreter that fails exactly as the original did. Compare the FULL `(major, minor)` against the minimum the TARGET needs, and verify a candidate interpreter by RUNNING it. Then assert the guard's EFFECT, not its code: a 3.9 invocation re-execs and reports the real verdict; with no suitable interpreter reachable the tool REFUSES with an explicit diagnostic and a non-zero exit instead of continuing and reporting every package as broken — a false sweep is worse than a refusal.

**Assert a union merge with diff OPCODES, not with size.** To prove one generation is a strict superset of another — the precondition for copying it onto the others without losing their content — diff the two and require the change blocks to be INSERT-ONLY: any `delete` or `replace` opcode means the richer side also DROPPED something, so the copy is not a union and the differences must be adjudicated line by line.

**A section that exists in BOTH generations is a MERGE OF TWO TEXTS, not an append.** Two copies of one section under one heading is a DUPLICATE heading in the merged file — a defect the package's own propagation checker reports — so appending your section to a copy that already carries one merges nothing, it creates the second copy. Take the richer text at ONE position and fold both sides' lessons into it. Decide which text is richer by CONTENT, not by which copy is yours: the copy you were editing is often the THINNER one, because a curator pass or another writer improved the sibling after you read it.

**A replaced LINE must be an INSERT-ONLY SUPERSET, and the test runs at CHARACTER level.** A mid-paragraph insertion makes the new line a superset of the old one while `old in new` is FALSE — the inserted sentences sit in the middle — so a containment assertion written that way reports a correct change as a defect and sends you hunting for content nobody dropped. Compare the two strings with a diff and require every non-equal opcode to be an insertion; a `delete` or `replace` opcode means the change really does drop content and must be re-derived.

**A re-run must not overwrite the BACKUP.** A repair script whose backup step copies the destination unconditionally records the POST-mutation bytes as the pre-edit state the moment it runs a second time, and the ledger's `before` manifest then describes a state that never existed in that profile's history. Make the backup step assert that the target does not already exist (or that it still equals the live bytes), and take the ledger's `before` from the previous entry's `after` for paths the ledger has already seen.

## A background writer can diverge the profiles without you

A curator pass, a post-turn hook, or any other writer that touches the ACTIVE profile's skill tree leaves its siblings holding the previous bytes. The resulting divergence looks exactly like an edit you made and forgot to propagate — and it may be neither.

**Attribute a divergence by TIMESTAMP and by LEDGER before you repair it.** Compare the differing files' mtimes against the window of your own edit, and read the target profile's curator ledger for an entry naming that skill. A file whose mtime PREDATES your edit window was not touched by you; treating it as your damage leads you to overwrite a sibling with bytes that drop someone else's contribution.

**Repair a background writer's divergence as a PROPAGATION, not a revert.** You cannot restore the pre-hook bytes, because the hook's output is already the newer generation — reverting deletes a real improvement. Port the hook's contribution to the siblings (back them up first), then verify digest equality across every profile. The rule "a divergent copy is a defect to REPLACE, not a file to edit in place" still applies: the hook edited ONE profile's copy in place, and the repair is to make the others match, not to hand-edit each of them separately.

**A curator mutation that touches one profile leaves the estate's byte-identity broken until someone propagates it.** A digest comparison across profiles is the check that exposes it, and a digest comparison that only covers the profile you edited cannot see it.

**A background writer's newer generation is also the BASE for anything else built from that package.** A port, a merge, or a report that quotes the package's behaviour reads the profile copy as its source, and a curator pass that improved that copy AFTER you read it leaves your output one generation behind. Re-read the profile copy and compare digests before shipping anything derived from it; if it has moved, re-base on the newer generation and re-apply whatever you normalised on the way out (profile names replaced, paths re-pointed), because a text substitution does not survive a substitution on its own.

**A verification that reports MISSING for a file you just copied is usually the VERIFIER's path expression, not a failed copy.** When one script both copies and checks, the two path expressions drift apart: a check that builds `<root>/<package-dir>/<relative-path>` while the copy writes to `<package-dir>/<relative-path>` double-counts the package segment and reports every file absent, even though the destination holds them all. Re-derive the check's path from the SAME base the copy used before concluding the copy broke. The companion assertion is that the destination holds no file BEYOND the source's file set — a path expression that concatenates the package segment twice nests a duplicate tree inside the package that still answers to the same skill name and doubles every file count.

## Watching the estate while a background writer works

A curator pass, a post-turn hook or any other unattended writer keeps editing the active profile's tree. Watching it is the same job as propagating it, with a timer in front of it: the rules below are what make an unattended run safe to leave running.

**Keep ONE stable merge base, taken once — never the newest backup.** The base a three-way merge resolves against must be the generation that existed BEFORE the writer's first change. Re-deriving it from the newest backup each cycle makes the base drift with the writer, so the merge resolves against a base that already contains the change and silently drops the earlier lessons the merge was meant to carry. Keep the base in its own snapshot directory and never overwrite it; a file with no base at all is reported, not guessed at.

**Classify per FILE: one profile changed is writer output, two or more is a conflict.** Compare each file against the baseline. A file differing in exactly one profile is that writer's contribution and propagates to the siblings; a file differing in two or more profiles is a conflict — leave it alone and report it, because overwriting it destroys one side's contribution without a trace.

**Propagate as a UNION and assert the union by OPCODES.** A propagated file must differ from the baseline only by insertions; any `delete` or `replace` opcode means the writer also dropped something, and the difference must be adjudicated line by line rather than copied over.

**Exclude everything that is not content.** Archives, caches, curator backups, lockfiles and derived manifests are estate STATE. Propagating them copies churn and can resurrect a package someone archived on purpose.

**The pending-upstream queue must ACCUMULATE.** A cycle that finds nothing new still owes the work it queued earlier, so a no-op run must not clear the queue. Drain an item only when it was ported or explicitly settled.

**State files written by two runners must be ATOMIC.** A background loop and a scheduled monitor can execute the same script at the same moment; a half-written JSON state file is worse than no state file, because the next run reads it as truth. Write to a temp file in the target's own directory and rename it over the target.

**The upstream step is a THREE-WAY merge onto upstream's CURRENT generation, never a copy.** Merge the writer's delta onto upstream's own file with the stable base as the merge base: upstream's wording survives, the branch's deliberate differences survive, and only the writer's additions land. Copying the profile file over upstream's destroys upstream's text; merging with the sides reversed inverts the polarity and writes upstream's own content back to it.

**Resolve the upstream path by EXACT CATEGORY PATH, then by a UNIQUE basename, and refuse an ambiguous match.** Two packages can share a basename, and a wrong resolution writes one package's lesson into another package's file.

**The unattended cycle's guards decide what it may do without a human.** A merge conflict stops the cycle and reports; a failed gate unstages and does not push; a dirty worktree is not touched; a missing worktree is reported rather than recreated blindly; a failed push leaves the commit local. Each guard aborts BEFORE anything reaches the remote.

**Stage by PATH and run every gate before committing.** The order is stage → generate docs → lint → test → commit → push, so a failure anywhere leaves the tree staged and recoverable rather than committed-and-broken.

**Run the gates INSIDE the repo's environment, and read a gate's refusal as a statement about the ENVIRONMENT until you have checked.** A gate script pinned to a newer interpreter than the ambient shell resolves exits with a version complaint having judged NOTHING, and that complaint reads exactly like a verdict on the change. Run the gates through the checkout's activation (`source ./activate`) or its virtualenv, and treat an interpreter complaint as a report about the interpreter — `python3 --version` in the same shell answers it in one command. A cycle that attributes such a refusal to the content never carries the lesson, and reports a failure that no amount of editing can clear.

**Prove the cycle end to end against a LOCAL remote before trusting it to push.** Make the worktree, the branch and the push target overridable, point the push at a local bare repository, and run the whole path — propagation, merge, gates, commit, push, ledger. A cycle that has never completed its path is a script, not a mechanism.

**A chained shell command whose `cd` fails runs the REST of the chain in the PREVIOUS directory.** With `;` chaining, a failed `cd` leaves the shell where it was, and the following commands then mutate the real worktree or the real remote — repointing a live SSH remote, checking a test branch out over the production branch, or pushing to the wrong place. Assert the directory after each `cd` before any mutating command, and never chain a setup `cd` into a mutation without that guard.

**After a smoke test, remove the fixture from EVERY profile and from the upstream worktree, and verify the residue is gone.** A marker left in one profile propagates on the next cycle, and the conservative conflict rule then refuses to re-sync a file that three profiles hold in three versions. The repair is to copy the known-good copy over the others and refresh the baseline — not to wait for the watcher to resolve a divergence it is designed to refuse.

**Scope a ref-scoped git query to the ref.** A remote with thousands of branches answers a bare `ls-remote --heads` with all of them, which buries the one branch you asked about; name the ref.

**A schedule card needs a click; a background loop does not.** When the cycle
should run on a cadence, run it from a persistent background process and treat
the scheduled card as the optional, human-approved variant — a card nobody
answers saves nothing.

**A watcher's notification budget is FINITE and PER PROCESS, and exhausting
it is SILENT.** The runner keeps working, but it stops waking the human on
real changes — it falls back to notifying only when it exits, which for a
long-lived watcher means never. The budget is per process, so the repair is
to restart the watcher for a fresh one; leaving it running trades a working
alert channel for a quiet process. Keep an INDEPENDENT monitor — a scheduled
job reading a one-line status — as the backstop, so the alert path does not
depend on one process's remaining budget.

**An unattended agent's prompt is its MAP, and it must enumerate every
target it can act on.** A judgment prompt written for one target goes blind
when a second target appears: the agent resolves the wrong worktree, or
adjudicates a conflict it has no branch for. When the pipeline gains a
target, update the prompt in the same change — and re-read the STORED
prompt afterwards, because the prompt file on disk and the prompt the
scheduler actually runs are two things.

**The unattended push must never FORCE, and the prompt must say so.** A
branch rewritten locally is not a fast-forward, so the push fails — and that
failure is the CONSENT GATE working. A prompt that does not forbid
force-pushing lets the agent read the failed push as an obstacle and remove
the gate by adding `--force`. Forbid it in the prompt as well as in the
push command: the command is the backstop, the prompt is what stops the
agent from reaching for it.

**The change signal must be a STABLE SUMMARY LINE, not the whole report.** A
watcher that compares the entire output fires on any change in the report's
SHAPE — an edited note, a renamed branch, the transition from a first run to
an idle one — and a watcher that cries wolf trains the human to ignore it.
Have the cycle print one machine-stable summary line (counts of what
propagated, what is queued, what was adjudicated) and compare only that;
keep the prose for the report you print when the summary changes.

**The queue settles PER TARGET and PER CONTENT, so the same file can be done
on one branch, still owed on another, and owed AGAIN after the writer edits
it.** Keep the settlement record per upstream target and compute the pending
set as the files unsettled on ANY target; one global "done" flag drops the
work on the branch that never received it. Store the content hash beside the
settlement, because a settlement is void the moment the file's bytes change —
a name-only record silently skips the writer's NEXT edit while the queue
reports itself empty. The merge side of this rule is in
`references/porting-changes-upstream.md`.

**Take the settlement's hash at PORT time, not at settle time.** Copying and
settling are two separate moments, and the writer can edit a file between
them. A hash read when the queue is updated describes the LATER content, so
the record claims an edit reached the target when only the earlier one was
carried — and because that recorded hash then MATCHES the source's current
bytes, the edit is retired permanently and the queue reports itself empty
while the lesson never arrived. Record the fingerprint of the content that
was actually copied, and let a later edit differ from it.

**A pending list must be DERIVED, not STORED.** A stored pending list
outlives the rule that produced it: a target that is skipped in a cycle
keeps whatever list it had, so one stale entry there keeps a file queued for
ever — reported on every tick and retired by nobody, because the target that
would retire it does not own it. Recompute every target's pending list from
the ownership rule and the LIVE fingerprints, and take the queue to be the
union of those lists.

**The ownership rule must have ONE implementation, and both the router and
the queue must call it.** Two components that each decide which target owns a
file drift apart as soon as a target is added, and the drift is silent: one
routes the file to a branch that does not carry the package while the other
keeps it queued there for ever. Keep the rule in one place, and have the
route decision and the pending computation read the same function.

**A settlement records PUBLISHED state, and a merged-but-unpushed worktree
is PREPARED state.** A merge can succeed into a worktree whose branch was
never pushed: the content exists locally, the commit is ahead of the
remote, and the target's PR still shows the old file. A settlement written
at that moment tells the queue the work is done, so the file never reaches
the target that actually needs it. **Settle a target only after that
target's push has landed.** This is why the merge step must not treat
"already present in the worktree" as a terminal state on its own — that
phrase covers both a published file and an unpublished local merge, and
only the settle-after-push path can tell them apart.

**A FAILED run leaves its prepared state in the worktree, and the next run
reads that state as DONE.** A gate that fails after the merge leaves the
merged file sitting in the worktree, so the following cycle's
"already present in the worktree" check reports it as carried and never
commits it — the lesson stays prepared forever. After a failed run, RESTORE
the worktree to the last published state, and let the next cycle re-derive
the merge from scratch.

**Every pending item needs a RESOLUTION: an owning target or a recorded
adjudication.** Ownership is what routes an edit to the branch that carries
the package. A file that belongs to no target — a general reference rather
than a package member — stays pending on every tick, so the queue never
reaches zero and the cycle keeps reporting work it can never finish. Route
it to the target owning the surrounding scope, or record it as adjudicated
with its reason so it is not re-offered forever.

**A hand adjudication must SURVIVE every rewrite of the queue file.** The
queue is rewritten by the propagation step, the port step and the settlement
step, and a rewrite that drops the adjudication map re-offers a file that was
deliberately NOT ported — the cycle then reports a conflict about a
generation you already decided about. An adjudication is a decision, not a
queue entry: carry it through every write.

**Two runners must not RUN the same cycle, and atomic state writes do not
prevent it.** Atomic writes stop a half-written state file; they do not stop
two cycles merging, gating and pushing over each other's worktree. Take an
exclusive lock around the cycle and have the loser print the same summary and
exit, so the summary stays the comparison baseline.

**A notification naming a runner you already KILLED is a stale drain.**
Killing a background process does not cancel a notification it already
queued. Check the process id before acting on one: if the id is gone, the
event it describes is history, and re-running the cycle tells you whether
anything actually changed.

## Pitfalls

- **Three generations of one skill across profiles is a MERGE, not a copy job.** Neither generation is a superset — each carries contributions the others lack — so copying one over the others destroys content. Diff the generations line-by-line against the upstream baseline, union the contributions, keep the merged copy profile-neutral, and install identical bytes verified by digest.
- **A merge whose design is settled but never WRITTEN has produced nothing.** The design phase of a merge is unbounded, and every extra read-only probe after the plan is settled re-decides a decision instead of verifying one. Persist the plan as an executable manifest and apply it, then verify by digest — verification is a post-write step, not a substitute for the write.
- **A cross-profile CORRECTION is not a wholesale sync.** See *Propagating
  a finding into another profile's tree* above: port the finding and the
  canonical reference, patch the destination's prose in place, and never
  overwrite its `SKILL.md` with the source's.
- **A trim applied to one profile's copy does NOT propagate, and re-running
  it against the sibling is usually wrong.** The two copies are different
  documents: the sibling may lack a reference file the source has, may carry
  one the source lacks, and may already hold the CORRECTED form of a
  paragraph the source still carries in its stale form. Read the sibling's
  own text and reference set before reusing any part of the source's trim,
  re-derive every assertion from the sibling's bytes, and verify each copy
  in its OWN profile — `skill_view` resolves within the ACTIVE profile only.
  **Classify the sibling BEFORE trimming it — absent, archived-only, and a
  different generation are all NOT trim targets.** A sibling with no live
  copy has nothing to trim; a sibling whose only copy lives under
  `.archive/` is not loadable by name; and a sibling holding a DIFFERENT
  generation (different version, different layout, different reference set)
  is a different document whose content your trimmed text would DESTROY.
  Judge each on its own numbers and report it as absent, archived-only, or
  left alone — never copy your trimmed text into it.
  Procedure: the `hermes-agent-skill-authoring` skill, under its
  `references/trimming-an-oversized-skill.md`.
- **A request to trim a SCOPE names a scope, not a skill.** "Trim the other
  profiles too" does not mean "copy this skill there." Scan every live
  `SKILL.md` in the named scope for the cap first — the over-cap file there
  is often a DIFFERENT skill, and the skill under discussion may be absent,
  archived-only, or a different generation. Copying a trim into the scope
  instead of scanning it hides both.
- **A method reference's CANONICAL BYTES propagate; a SKILL.md trim does
  not.** These two rules look contradictory and are not: a reference file
  that owns a method is ONE artifact whose content must be identical
  everywhere it is installed (install the canonical bytes, then verify by
  digest — a divergent copy is unchecked, not clean), while each profile's
  `SKILL.md` is its own document whose trim must be re-derived per copy.
  When a method reference changes, port the new bytes to every profile that
  holds it and verify digests; when a skill's SKILL.md is trimmed, redo the
  trim per profile from that profile's own text.
- **An archived skill is not a live skill.** Skills under `.archive/` are
  not loadable by name, so a finding destined for one cannot reach a
  session that reads it. Sweep archived trees for content that a live
  skill still points at, but report an archived counterpart as absent from
  the live tree rather than patching it and implying it is now covered.
- **A copy you are porting from may itself be STALE.** A file that was once
  byte-identical across profiles drifts as one profile's copy is improved. When
  a method reference is the thing being ported, compare it against the
  profile that OWNS the method, not only against the destination you are
  filling — the intermediate copy can be an older, thinner version and
  importing it propagates the stale version forward. Diff by content, not by
  existence: "the file is present" is not "the file is current".
- **A source skill's name may not exist in the destination.** Porting a
  pointer verbatim produces a link that resolves to nothing, and one that
  names the wrong skill produces a link that resolves to the wrong
  content. Resolve every cross-skill pointer against the destination's
  own inventory.
- **Resolve cross-skill pointers against the PROFILE's skill tree, not
  the profile root.** A pointer like "the `openclaw` skill's
  `references/x.md`" (OPTIONAL: the quoted example names a sibling that
  need not be installed) resolves inside the named skill's own directory, so
  the inventory must be built from that profile's `skills/` tree (skipping
  `.archive/`). Pointing the inventory at the directory you happen to be
  inspecting reports every sibling pointer as broken, and building it from
  the profile root reports pointers as resolved that no skill can reach.
- **A skill's support directories may not exist in the destination.** A
  profile that never received a method may have no `scripts/` and no
  `references/` under the host skill, so a copy step that assumes them
  silently writes nothing or fails midway. Create the directories first,
  and check the host skill's `SKILL.md` for a routing row afterwards —
  a checker installed where no future session is pointed at it is a
  checker that never runs.
- **`skills_list` shows only the current profile.** Absence from the list is not absence from disk; read the destination tree directly.
- **Copying a category directory into a destination that already has one nests it.** Copying `linkedin/` into a destination that already has `linkedin/` yields `linkedin/linkedin/li-post/…`. Use the `/.` form, then verify with a file-count diff between the nested copy and the top-level one before deleting the nested one.
- **A diff line count is not a content-loss signal.** Relocation into reference files is the common explanation; grep the references before reporting loss.
- **Overwriting `SKILL.md` silently drops the destination's own sections** even though its reference files survive on disk — an orphaned reference with no pointer to it. Back up, then restore the sections.
- **Do not merge transcripts, session databases, cron stores, or plugins while syncing skills.** Those are separate state with their own isolation rules; a skill copy must not drag them along.
- **Preserve destination-only skills.** A sync adds what the source has; it never deletes what the destination has.
- **Resolve a named `scripts/` or `references/` path against the SKILL ROOT, not the directory of the file that names it.** A path written inside `references/<file>.md` is still relative to the skill directory that holds `SKILL.md` — not to `references/`. Resolving against the referencing file's own directory reports false breaks (a `scripts/<script>.sh` that really exists), and resolving against the profile root reports false resolves.
- **Verify the count you claimed.** Count the copied skills in the destination and compare with the number you intended to copy before reporting completion.
- **The destination's live inventory decides the replacement, and it
  differs per destination.** The same archived name may be live in one
  profile's tree and absent from another's, so the SAME source line can
  need DIFFERENT replacement text in different profiles. A shared
  replacement set fixes one destination and breaks another. Resolve every
  pointer against the destination's own live inventory — including the
  names that happen to be live in the SOURCE profile, which are the ones
  most tempting to reuse.

- **A merged package must pass the pointer hygiene it teaches, in EVERY file
  it ships — not just its `SKILL.md`.** The prose that names a sibling's
  `scripts/` or `references/` usually lives in the REFERENCE files too, and a
  merge is exactly when those files get copied wholesale from a sibling
  profile. Fixing the sibling pointer in `SKILL.md` and leaving the same
  pointer in `references/frontmatter-standards.md` ships a broken instruction
  to every profile where the sibling is archived-only. Scan the whole package
  for load-position pointers, not the entry document.
- **The pointer-hygiene fix is to SHIP the referenced file, not to paraphrase
  it away.** When a merged package's prose points at a method file the sibling
  owns, copy that file INTO the package and repoint the prose at the local
  path. A sibling's `references/<method>.md` is the package's own content
  once the package depends on it — and shipping it removes the profile-
  dependent resolution entirely.
- **A package that ships a checker must also ship the checker's DEPENDENCIES.**
  A copied `scripts/probe-*.py` may itself reference a sibling's `scripts/`
  file by path. Run the shipped checker against the shipped package in every
  target profile: a checker that reaches outside its own package resolves
  differently per profile, so its PASS means different things in different
  trees.
- **INSTALL the live package BEFORE renaming a colliding archived copy.** The
  sanctioned archive-rename tool refuses to act while the old identity is
  still live, and it re-keys the USAGE RECORD from the old name to the new
  one. Renaming first leaves the live skill with no usage record and no
  install provenance; renaming second leaves the live skill clean and the
  archived copy carrying its own record.
- **A renamed archived copy keeps its bytes; only the identity line moves.**
  Assert the rename changed EXACTLY ONE line of `SKILL.md` (the `name:`
  line) and left every other byte identical, then diff the renamed directory
  against the pre-rename backup to prove it. The archive's content is the
  historical record — a rename that also reformats it destroys evidence.
- **Re-run the archive-reference probe AFTER installing, not only before.**
  Installing a merged package into a profile that lacks the sibling it used
  to point at is the moment the dead pointers become live. The pre-install
  scan cannot see them: the file was not in that profile yet.
- **An already-in-sync package needs an ADJUDICATION, not a mutation.**
  Decide whether the installed tree should change at all and change only
  what the audit supports; report "no change needed" with the proof instead
  of manufacturing a change.
- **An upstream standards sweep leaves the local copy holding deleted
  boilerplate.** Take upstream's wording for that class of text while
  keeping local enhancements byte-for-byte — and classify per LINE, because
  one file holds both at once.
- **Audit scope = edit scope.** A read that cannot change a decision consumes
  the budget the write needs; fix the candidate edit set first, then gather
  evidence only for candidates.


## Merge lessons: repairing `related_skills` across a three-profile estate

**(1) The count you are handed measures the CHECKER until the checker's scope is
derived.** The sweep reported 49 dead `related_skills` entries across 25
packages. Re-deriving the same question against the profile that actually
HOLDS each package split those 49 into 23 genuine dead entries in 7 packages
and 26 artefacts of the checker: every one of the 26 named a skill that was
live in the holding profile and absent from a profile the package was never
installed into. The defect was in `scripts/audit-skill-frontmatter.py`, which
resolved every package against one all-roots index. **Fix the checker's scope
and RE-COUNT before quoting a number; report the raw count and the corrected
count separately, each labelled by what it measures.**

**(2) Group by the BYTES a package ships, not by the roots you supplied.** Two
copies of one skill are ONE package while their `SKILL.md` bytes are identical,
and become separate packages the moment those bytes diverge. The auditor now
groups on the digest of `SKILL.md`: an identical copy shipped to several
profiles is resolved against every member of that group, while a copy whose
bytes have diverged is resolved against its own profile alone. A skill
installed in one profile is never scored against a profile it does not ship to.
**The grouping key is the artifact the reader actually receives, so it is the
artifact the checker must resolve against.**

**(3) The false-positive half is the DANGEROUS half.** A false positive points
at an entry that resolves perfectly well in the profile that holds the package,
so "repairing" it replaces a working cross-link with an empty list or a wrong
name - the audit destroys the thing it was sent to protect. **Sort raw findings
into genuine and false before touching anything, and never bulk-apply a
replacement to a finding you have not classified.**

**(4) Resolve against the profile that HOLDS the copy, and check the
replacement there.** The house rule is "replace each dead name with a skill
that is LIVE IN THAT PROFILE", and this estate's profiles differ: `xurl` is
live only in `alpha`, `hermes-agent` is live in `default` and `alpha` but not
`beta`. Two `alpha`-only packages were repaired with `alpha`-local names, while
the `beta` copy of `coding-agent-cli` - a genuinely divergent copy whose list
is already empty - was left untouched because it had no dead entry to repair.
**Repair each profile's copy against that profile's own inventory; a single
replacement string copied across profiles fixes one profile and breaks another.**

**(5) The replacement value is the frontmatter `name:`, never the directory
basename.** `audiocraft` was the DIRECTORY `mlops/models/audiocraft`; the
loadable identity is `audiocraft-audio-generation`. Writing the basename into
`related_skills` produces an entry that resolves nowhere. **Read the
candidate's `name:` and assert it resolves in the holding profile before
writing it.**

**(6) A dead name whose content was ABSORBED points at the absorbing skill, and
the absorbing skill's own text is the evidence.** `excalidraw`'s material lives
in `creative-visual-generation` under a section headed "Absorbed from
`creative/excalidraw`", so two packages that pointed at `excalidraw` now point
at the absorbing skill instead of losing the line. The same signal resolved
the Kanban pair: `kanban-orchestration`'s own description says it consolidates
`kanban-orchestrator` and `kanban-worker`, and the live worker lane is
`kanban-codex-lane`. **Repoint rather than delete: the advice the line carries
is still true of the skill under its new name.**

**(7) A TOOL name in a list of SKILL names is a dead entry.** `image_gen` and
`video_gen` are Hermes tool labels, so they cannot resolve to a `SKILL.md` in
any profile. Image generation was already carried by the live
`stable-diffusion-image-generation`, and the video procedure already lives
inline in the package's own ComfyUI section, so both tool labels were removed
rather than replaced by an adjacent job. **A tool reference belongs in prose,
not in a list whose contract is loadable skill names - and when a name resolves
but does the ADJACENT job, it is a broken pointer the loader cannot see.**

**(8) Metadata pointers and prose pointers are different defect classes, and
the same name can be correct in one and dead in the other.** `rss-feeds` and
`reddit-reading` are upstream-only skills that are NOT installed here, so in a
`related_skills` list they are dead entries; in prose they are legitimate
OPTIONAL install targets, exactly as `grounded-citations` already documented
them. **Repair the metadata to live names, and where prose instructs loading an
absent skill, repoint it at the live equivalent and keep the upstream name as
an install target with its install command.**

**(9) A copy with no defect keeps its bytes.** `beta`'s `coding-agent-cli` is a
different generation of the same skill with a different list. It had no dead
entry, so it was not touched. **Repair per copy; never flatten a divergence
you did not find a defect in.**

**(10) Back up before the first write, and record the ledger per profile.** Every
file this repair touched was copied to
`~/.hermes/backups/skills/related-skills-pre-repair-20261229/` before the first
edit, and each profile received its own ledger entry with the before/after
SHA-256 of every file it changed. **The backup and the ledger are written
BEFORE the mutation, not reconstructed afterwards - that ordering is what makes
a failed write recoverable instead of merely explainable.**

**(11) The installed tool and the house rule can drift apart, and the rule is
usually already written.** The authoring package's `SKILL.md` and
`references/archive-integrity-audit.md` already described the target-profile
scope, the byte-identity grouping and the false-positive danger - while the
`audit-skill-frontmatter.py` shipped beside them still implemented the
all-roots rule. The documentation was never the problem. **Before changing a
rule, check whether the rule is already written and only the tool is stale,
and read the INSTALLED script's semantics rather than assuming the prose
describes what the code does.**

**(12) The scope table's third row contradicted the tool's own self-test, and
the self-test is the arbiter.** The rule for a package held by one profile said
"a name live only in a profile that does NOT hold the package is not a defect
here" - the inverse of what the checker does. The checker's self-test settled
it: a package present in one profile whose entry resolves only in a DIFFERENT
profile must be REPORTED, because the reader holding that package cannot load
the name. The row now says that, and the phrase that invited the inversion is
gone. **When prose and a checker's own test cases disagree, the test cases are
the behaviour and the prose is the bug: read the assertions before trusting the
sentence.**

**(13) A repaired checker's ZERO is not proof it still detects.** The census
that reported 0 dead entries could have come from a checker that had been
corrected into blindness - a scope fix and a broken scope fix print the same
number on a clean estate. The proof is a negative control: plant a known-dead
entry on a COPY of the tree, assert the checker reports it and names both the
package and the entry, assert the scope cases still give their expected
verdicts (identical copies -> one group, a divergent copy -> judged alone, a
package held by one profile -> judged against that profile alone), and assert
the live trees' digests are unchanged before and after. **A clean estate
proves absence, never sensitivity; after changing a checker's semantics, a
clean run alone cannot certify the repair.**

**(14) A test fixture that contradicts the checker is a SUSPECT FIXTURE
before it is a checker bug.** Two fixture faults produced two false alarms
here, and both pointed at the checker: an EXPECTATION INVERTED (asserting a
name live only in a non-holding profile must be ignored, when it must in fact
be reported), and a FALSE PREMISE (the "should not report" case named a helper
that lived in a DIFFERENT profile than the case put it in, so the case was dead
for an unrelated reason). **Check the fixture's own premise - is the named
helper actually live in the profile the fixture claims? - and check the
checker's assertions, before touching the checker; making a checker satisfy a
broken fixture blinds it.**

**(15) The ledger's `before` hash must be the bytes on disk immediately before
THAT mutation, and the prior entry's `after` is the authority - not the
backup taken first.** The backup predates an earlier repair, so using it for
a later change records a hash for a state that never existed in that profile's
history. The first entry written here did exactly that, and had to be
corrected in place. **Take the `before` from the previous entry's `after`
manifest for paths the ledger has already seen, and cross-check it against
the backup - a disagreement means a background writer changed the file in between,
and the entry's `after` is the correct `before`.**

**(16) The repair set and the PORT set are different sets, and the REPO tree
is a fourth universe beside the profiles.** The 23 dead entries repaired here
were dead in the PROFILES, and every one of them was re-checked against the
upstream tree before the port: `excalidraw`, `rss-feeds` and `reddit-reading`
ship upstream as optional skills, so they are LIVE in-repo and porting the
repair would have deleted a working cross-link, while `kanban-worker`,
`kanban-orchestrator`, `image_gen`, `video_gen` and `audiocraft` are not
current upstream package identities at all and have no in-repo equivalent to
preserve. **A profile-scoped repair is not automatically a repo defect:
re-resolve every changed entry against the repo's own inventory, and port only
the entries that are genuinely dead THERE.** Audit the repo tree as ONE root -
passing `skills/` and `optional-skills/` as two roots invents a target profile
per root and manufactures findings the one-root run does not. The repo's own
gate may live in `tests/` rather than in `tools/`, and it resolves entries by
DIRECTORY name while the loader resolves by frontmatter `name:`, so an entry
must satisfy both keys. **Upstream's live value is preserved even when the
local copy is empty: "the local copy is empty" is not evidence the repo entry
is wrong, because the two trees have different inventories.** A name found
inside a fenced YAML example is not a live entry and must never be
"repaired". Port procedure, gate inventory and git mechanics:
`porting-changes-upstream.md`.
