# Trimming an oversized SKILL.md

Depth for the always-on rules in SKILL.md's "Size Limits" section.

## The cap, and which path enforces it

`MAX_SKILL_CONTENT_CHARS = 100_000`, defined in `tools/skill_manager_tool.py`.

It is a **write-path** guard. Reads are not truncated — `tools/skills_tool_plugin.py::_read_skill_text()` returns the whole file — so an over-cap SKILL.md still loads by bare name and still serves every `references/` file. Over-cap is a management problem, not a broken skill: do not spend a session "repairing" one.

Two consequences:

- `skill_manage` can never write that file again, because it validates the RESULT against the cap. The escape hatch is editing the file directly (`write_file`/`patch` on the skill path), after which the managed path works again. You still owe a load check (`skill_view("<name>")`) afterwards, because the file is no longer under the tool's guard.
- A file that is ALREADY over the cap cannot be brought under it through `skill_manage` at all — even a net-negative patch is refused when the file starts over the limit.

## Validation is PER OPERATION, so batch order matters

Each operation in a `skill_manage` batch is validated against the file as it stands **after that operation**, not against the batch's end state. So a batch whose LAST operation buys the room still fails on its FIRST operation, and the whole batch rolls back.

- Put the trimming operation FIRST and the addition SECOND.
- When the file starts over the cap, every operation must be individually net-negative.
- When the file starts just under the cap, the addition may be net-positive as long as the file stays under after that operation.

## Trim a SCOPE, not a skill

A request to "trim the other profiles" / "trim the other trees" names a SCOPE, not a skill. The skill you just trimmed may have no copy in that scope at all, and the file that IS over the cap there may be an unrelated skill.

So scan the scope before planning anything:

```bash
python3 scripts/skill-estate-scan.py --skill <name-you-just-trimmed>
```

The scan reports every live `SKILL.md` over the cap in each profile (worst overshoot first), the ones within a few thousand chars of it, and — for the named skill — whether each profile has a live copy, an archive-only copy, or none.

**The over-cap file is often NOT the file under discussion.** This scan is what turns a request that looks like a no-op into real work: without it you either copy a skill into profiles that never needed it, or you report "nothing to do" while a 159k-char file sits in three profiles over the cap. Both outcomes are worse than a two-minute scan.

**The scan is cheap; the design is not.** Read the candidates before cutting. An over-cap file whose bulk is one huge inline catalog is a different job from an over-cap file whose prose is duplicated elsewhere.

## Measure the COPY you are editing

Each profile holds its own `SKILL.md` for the same skill, and they diverge as edits land in one tree and not the others. A copy under the cap is patchable while a sibling copy over the cap is not, and a fix that is "obvious" in one profile may already be applied in another. Read the target profile's file and measure it before planning the edit.

## Propagating a trim to a SIBLING profile

A trim applied to one profile's copy does NOT propagate by itself, and re-running the same trim against the sibling is usually wrong — the two copies are different documents.

**First establish whether the sibling is a trim target AT ALL.** Three states, only one of which is a copy to trim:

| Sibling state | What it means | What to do |
|---|---|---|
| no live copy (archived only, or never installed) | nothing loads it by name | nothing to trim — report it as ABSENT; do NOT create the skill |
| a different generation (different frontmatter version, layout, or reference set) | it is not the file you trimmed | judge it on its OWN numbers; if it is already under the cap, leave it alone and say so |
| the same generation, still over the cap | the same document, untrimmed | trim it as its own package, with every assertion derived from its bytes |

Detect the generation by frontmatter version, layout, and reference set — never by name equality. Same name ≠ same file. Copying your trimmed text into a NEWER generation DESTROYS content it carries and you do not, and "the other profiles now match" is a false claim when the file you copied into was a different document.

**Treat the sibling copy as its own package.** Before reusing any part of the first trim:

1. **Diff the two packages, not just the SKILL.md.** The sibling may lack a reference file the source has, may have one the source lacks, and may carry its own reference files that own the same topic. A reference file's absence is a signal to look for the sibling's OWN destination for that depth, not to copy the source's file over it.
2. **A reference file in the sibling may ALREADY be a superset.** Compare content, not file names — if the sibling's version covers everything the source's does, the source's file is the copy to take, and the sibling's own additions are the ones to preserve.
3. **Preserve the sibling's unique claims.** A paragraph the sibling carries and the source does not is not redundancy. It may be a claim the source has since corrected — in which case the sibling's text is the STALE half and must be corrected, not copied forward.
4. **Move the sibling's unique depth into the sibling's OWN references.** The destination reference must already exist in THAT tree. Adding a new reference file per trimmed section reproduces the per-session dump shape in every profile.

**A paragraph the sibling already corrected is not stale text.** Read the sibling's paragraph before writing an assertion about it: the sibling may already carry the CORRECTED wording that the source still carries in its stale form, so an assertion written for the source's shape ("this exact stale paragraph must be absent") trips on a paragraph that was never wrong there. Assert on what the sibling actually says.

**Re-derive every assertion from the sibling's bytes.** Character counts, region boundaries, anchor counts and pointer counts are all properties of the file being edited. An assertion carried over from the source's numbers is wrong the moment the two copies differ, and it fails in a way that reads like damage rather than a stale expectation.

**Verify each copy in ITS OWN profile.** `skill_view` resolves within the ACTIVE profile, so it shows that profile's copy. Load the sibling's copy with that profile's home and read it with the loader's own `_find_skill_dir` / `_read_skill_text`.

## Size sections fence-aware

A `#` line inside a fenced code block is NOT a heading, and a naive `^#{1,6}` scan mis-sizes every section below it — the section boundaries and therefore the savings estimates are wrong.

Strip fenced regions before counting. `scripts/skill-size-report.py` does this and prints, per skill:

- total characters vs the cap, and the headroom left (and whether the file is over it),
- per-section character counts with fences excluded,
- for each section, how much of it is DUPLICATED prose (already carried by a `references/` file or by another section) versus UNIQUE prose,
- the sizes of the skill's `references/` files, so the destination can be chosen by fit.

```bash
python3 scripts/skill-size-report.py <skill-dir> [<skill-dir> ...]
```

Stdlib only; runs on `/usr/bin/python3` (macOS CommandLineTools Python 3.9).

## Split DUPLICATED from UNIQUE prose

Compare each candidate paragraph against the existing `references/` files and the rest of the body:

- **Duplicated** — found elsewhere → may be dropped. The other copy already carries it.
- **Unique** — found nowhere → must MOVE to a reference. Deleting it loses information no other file holds.

The point of moving depth out is to preserve the unique parts, not to delete prose. A trim that drops unique procedures is a lossy trim.

## Move depth into a reference that ALREADY exists

Move unique paragraphs into an existing topical reference that covers the topic. One new `references/` file per trimmed section turns the skill into a per-session dump — the shape to avoid. A `references/` file needs no SKILL.md pointer to be reachable, so relocated depth costs zero index characters.

## Check upstream before designing the split

A skill installed from the hermes-agent source tree can be an OLDER layout than the source now ships. The source tree (`<hermes-home>/hermes-agent/optional-skills/<category>/<name>/`, and the equivalent for bundled `skills/`) may already have solved the over-cap problem the installed copy still has — typically by moving one huge inline catalog into `references/`.

Look before you design:

```bash
ls ~/.hermes/hermes-agent/optional-skills/<category>/<name>/
diff ~/.hermes/hermes-agent/optional-skills/<category>/<name>/SKILL.md \
     ~/.hermes/skills/<category>/<name>/SKILL.md
```

Adopting upstream's split gives you the fix without inventing one, and it settles the sync question in your favour: a tree that still matches the manifest's origin hash is treated as pristine and OVERWRITTEN on the next sync, while a tree that already diverges is kept as user-modified. Keep the installed copy's own frontmatter and any local additions, so the tree stays diverged and survives the sync.

**Upstream is authoritative for content, not for identity.** Upstream may have renamed the skill or rewritten its description; the installed copy's `name:` and description are what the estate loads. Confirm upstream is a superset before adopting it — prove containment, do not assume it (see the losslessness proof below).

## Land with headroom

One section's savings can leave you three characters under the cap, which unblocks nothing and blocks the next edit again. Trim a coherent SET of sections that share a topic, move their unique paragraphs together, and stop while real headroom remains.

## Apply the edit as an exact, assertion-guarded replacement

Build the new body in memory, assert everything, then write once. Writing first and validating afterwards leaves a half-applied tree when an assertion trips.

Guard four things:

1. **The source still matches the plan.** Record the file's size and content hash before planning; re-check them before writing. A concurrent edit invalidates every anchor and count you computed.
2. **The boundaries still match.** Locate the region by its anchor lines (the heading that opens it, the heading that follows), not by hard-coded line numbers, and assert the anchor text is exactly what you expect.
3. **The result is what you intended.** Assert: character count strictly under the cap; every reference pointer resolves; the stale text is ABSENT; the sanctioned text is still PRESENT; the prefix and suffix outside the replaced span are byte-identical to the original.
4. **Every reference file you touch staged successfully.** Apply all reference edits in memory first and assert each anchor count before writing any of them — an anchor that no longer matches must abort the batch, not leave three of four files updated.

### Scope removal assertions to the exact stale text

A removal assertion written as a keyword ban rejects a correct edit. The keyword legitimately survives somewhere the stale paragraph did not live:

| Assertion | Why it wrongly failed | Assert instead |
|---|---|---|
| `"double-fork" not in new_text` | the word survives inside the *sanctioned negation* ("NOT a double-forked … helper") and inside an unrelated rule elsewhere | the exact stale paragraph is absent AND the sanctioned sentence is present |
| `"launchctl kickstart" not in new_text` | the command name survives inside that same negation | same |
| `new_text.count("references/x.md") == 1` | the pointer already appeared elsewhere in the body | derive it: old count − occurrences inside the replaced region + occurrences you add |

The rule: **removal assertions name the stale text; count assertions are derived, never guessed.** A guessed count is wrong the moment the pointer already exists somewhere else, and the failure reads like damage when it is only a stale expectation.

### Four guard bugs that reject a CORRECT edit

A guard that fires before the write has not damaged anything — it has refused to write. The danger is not the refusal, it is that a buggy guard sends you rewriting content that was already right. These four account for most false refusals:

| Bug | Why it rejects a correct edit | Assert instead |
|---|---|---|
| **Prefix containment** — the replacement EXTENDS the old text | the old characters are still present as the head of the new text, so an "old text is gone" check can never pass | assert the old SPAN is gone, not that the old CHARACTERS are: compare the region, or assert the new text equals old-plus-suffix |
| **Greedy line walk** — "all original lines still present" checked in order | the walk stalls at the first SUBSTITUTED line and reports every later line as lost | diff the two bodies and assert the diff's SHAPE (which lines changed, how many), never a subsequence walk |
| **`list.count()` compares ELEMENTS** | `["    tags: [a]"].count("tags: [a]")` is 0 — the element is not equal to the substring | count over the joined text, or count substrings with a generator |
| **Every hunk must satisfy BOTH directions** | a pure insertion has no removed side and a pure deletion has no added side, so requiring both per hunk is unsatisfiable | CLASSIFY each hunk as insertion, deletion, or replacement first, then assert per class |

The meta-rule: **a guard is a claim about the OLD bytes, derived from the OLD bytes.** When a guard fires, first ask whether the guard was derived from the same text the edit targets — a guard written against a sibling copy's bytes is stale, not the edit. And when a guard refuses the same edit twice for different reasons, the guard is wrong: two mutually inconsistent refusals cannot both describe one correct edit.

## Prove every removed claim kept a home

After the trim, list the claims the removed region carried and probe each for a **distinctive literal** in its destination reference — a function name, a threshold, a flag, a quoted string. A paragraph-level dup/unique analysis can label a paragraph "duplicated" while it is the only place that names `find_dashboard_port()` or its `>= 1024` threshold; dropping it is a lossy trim no size check catches.

- Probe with the literal, not a topic word — a topic word matches many unrelated lines and proves nothing.
- A failed probe is not automatically a loss: check case and wording first. One probe failed only on capitalization; another was a genuine drop of a literal that had to go back into the reference. Investigate every miss — do not dismiss it, do not panic-restore it.
- A claim you cannot place is either missing (restore it) or genuinely duplicated (the region was safe to drop). Say which.

### Sweep mechanically, do not only probe the claims you thought of

A hand-written claim list covers the claims you REMEMBERED. The ones you did not think of are exactly the ones a trim drops silently — a file path, a threshold, a tag shape — and they read as fine prose afterwards because the sentence around them survives.

So run the sweep mechanically: take every line the trim removed, pull out each distinctive token it carried (a backticked code span, a compound identifier, an absolute path), and probe each against the skill's CURRENT pool. `scripts/skill-trim-loss-probe.py` does this:

```bash
python3 scripts/skill-trim-loss-probe.py <skill-dir> --baseline <pre-trim SKILL.md>
```

Stdlib only; runs on `/usr/bin/python3`.

- The candidate list is NOT the loss list. A token can be an ordinary English word, and some candidates survive in another FORM (a reworded sentence, a different punctuation). Classify every candidate: restore a real one, dismiss a noise one with a reason. A candidate you cannot classify is a candidate you have not yet checked.
- A token that appears NOWHERE in the pool, in any form, is a strong candidate for a real loss — especially a path or a function name, because those are rarely paraphrased.

### Prove a wholesale region move is lossless

When ONE big region (a 150k-char inline catalog, a whole reference block) moves into ONE file, per-claim probing is the wrong tool — prove containment instead:

```python
import re
def norm(text):
    text = re.sub(r"[^A-Za-z0-9 \n]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

removed  = norm(region_being_removed)
candidate = norm(candidate_file)
assert removed in candidate                      # destination carries the whole region
at = candidate.index(removed)
prefix = candidate[:at]
suffix = candidate[at + len(removed):]
```

- **An empty prefix AND an empty suffix mean the candidate is EXACTLY the removed content.** A non-empty prefix/suffix means the candidate also carries extra material — often a newer upstream version, which is fine, but say so in the report rather than claiming a byte-identical move.
- **Normalizing is what makes the check survive reformatting.** Upstream prose differs in whitespace, heading decoration, and line breaks but not in content; the normalized comparison ignores exactly that.
- **Strip per-item metadata INLINE, never with a line-anchored regex.** `re.sub(r"(?m)^.*Created On.*$", "", item)` deletes the whole LINE — and when the item's content shares that line (a single-line catalog entry), it deletes the content too, so the losslessness check fails on the very body you are trying to preserve. Strip the metadata phrase and keep the line.

## Separate pre-existing checker failures from damage you caused

When a checker fails after your edit, run the SAME checker against a staged copy of the PRE-change tree and compare the failure sets. Stage that copy from the skill's own `references/` and `scripts/` plus the backed-up pre-change `SKILL.md`, then point the checker at that directory.

- Identical failures before and after = baseline noise. Report them as pre-existing and keep going; do not spend the session repairing them.
- New failures = your edit. Fix them before declaring the trim done.

## Verify after trimming

- The file's character count is strictly under the cap, measured on the file you edited.
- `skill_view("<name>")` still resolves the skill by bare name.
- Every `references/` pointer in the body resolves in the skill's OWN `references/` directory.
- **Prove reachability through the loader, not a glob of your own — and assert COVERAGE before believing a zero.** `_plugin_skill_linked_files(skill_root)` returns a dict of category → list of RELATIVE paths, or `None` when the skill has no support dirs; resolve each relative path against the skill root (`skill_root / rel`) or every file looks absent. Three ways this check lies, all of them silent: iterating the dict as a flat list yields zero files and reads as "every reference is broken"; treating a relative path as absolute makes every file look missing; and skipping entries whose type you did not expect yields "0 checked, 0 missing" — a FALSE PASS. **A linked-file audit that checked zero files is not a pass** — assert the checked count is greater than zero for any skill that has a `references/` directory, and cross-check one file with `skill_view("<name>", file_path="references/<file>.md")`, which exercises the real loader path.
- The moved paragraphs are present in their destination reference — proved by the per-claim probe above, not by eye — and the sections that held them still read correctly.
- **Verify the copy you edited, in the profile that owns it.** `skill_view` resolves within the ACTIVE profile, so it shows that profile's copy, not a sibling's. For another profile, load the skill with that profile's home (`HERMES_HOME=<profile root>`) and read it with the loader's own `_find_skill_dir` / `_read_skill_text`.
- **The loader helpers live in DIFFERENT modules — check both before concluding one is missing.** Skill discovery (`_find_skill_dir`) is in `tools/skill_usage.py`; the text and linked-file readers (`_read_skill_text`, `_plugin_skill_linked_files`) are in `tools/skills_tool_plugin.py`. A helper "not found" usually means the wrong module, not a missing API. `_read_skill_text` takes a `pathlib.Path`, not a `str` — pass `Path` instances or it fails on the string's missing `read_text`.
- **Use the Hermes venv interpreter for loader-backed checks** (`~/.hermes/hermes-agent/venv/bin/python`). The system `python3` is 3.9 and cannot import the agent payload's 3.10+ syntax, so a verification script that imports loader modules fails there for a reason unrelated to your change.

## Bundled skills: will sync keep the edit?

Bundled skills are re-synced against a manifest that records an origin content hash per skill. A tree that still matches that hash is treated as pristine and gets OVERWRITTEN on the next sync; a tree that already diverges is treated as user-modified and kept.

Before relying on an in-place edit of a bundled skill surviving, compare the skill directory's content hash against the manifest's recorded origin. If they match, the next sync can discard the edit — keep the change in a form that survives it (a reference file, or a patch stored outside the synced tree).
