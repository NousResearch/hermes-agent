# Archive integrity audit

**When this applies.** A finding has been propagated across the live skill
trees and the same question is now asked of the DORMANT ones: do the archived
skills carry this claim, and does anything still live point at them? Also
applies when a live skill's prose names a skill that exists only under
`.archive/`, so the instruction cannot be followed by any session.

This is a THIRD axis, distinct from the two you already have:

| Axis | Question | Usually ends in |
|---|---|---|
| Cross-skill propagation | Which LIVE skills make the affected claim? | edits to live siblings |
| Cross-profile sync | Which PROFILES carry it, and how does each get it? | edits per destination profile |
| **Archive integrity** (this file) | Do the ARCHIVED skills carry it, and does live material point INTO them? | a proven negative, plus edits to live pointers |

## The asymmetry that governs everything

An archived skill is DORMANT: no session can load it by name, because the
live tree is what the loader indexes. Two consequences, and they pull in
opposite directions:

- **Outbound defect — repair the LIVE instruction.** A live skill saying
  "load the `X` skill" where `X` exists only under `.archive/` is a broken
  instruction. Patching the archived file produces a corrected file no
  session can reach, and leaves the broken instruction in place. The
  archived counterpart is reported as ABSENT FROM THE LIVE TREE.
- **Inbound defect — usually report, rarely edit.** An archived file carrying
  a wrong claim is dormant guidance, so a live reader never meets it. Patch
  it only when the archive is cited as a canonical EXAMPLE that a live
  reader is expected to consult; otherwise report it and leave it dormant.

The rule to carry in a report: an archived counterpart is absent from the
live tree, and that is why the live instruction needed rewriting.

## Procedure

### 1. Inventory the archives and take a hash baseline FIRST

Archives are per profile, and the archive root is a sibling of the profile's
live tree:

```
<skills_root>/.archive/                 # default
<skills_root>/profiles/<name>/skills/.archive/
```

Inventory and hash every archived file before editing anything. The
baseline is what lets you prove at the end that the sweep did not quietly
become an edit:

```python
import hashlib, json, os, pathlib
roots = {
    "default": os.path.expanduser("~/.hermes/skills/.archive"),
    "alpha":   os.path.expanduser("~/.hermes/profiles/alpha/skills/.archive"),
    "beta":   os.path.expanduser("~/.hermes/profiles/beta/skills/.archive"),
}
before = {}
for prof, root in roots.items():
    for p in sorted(pathlib.Path(root).rglob("*")):
        if p.is_file():
            before[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
json.dump(before, open("archive_hashes_before.json", "w"), indent=1)
print(len(before), "files hashed")
```

Count ARCHIVED SKILLS as top-level directories that hold a `SKILL.md`. A
skill directory nested INSIDE another archived skill (a reference that is
itself a skill) is not a separate archived skill — counting it inflates the
inventory and makes the sweep look broader than it was.

**The archived-name universe and the archived-SKILL inventory are different sets.** A nested archived skill still contributes its `name:` to the machine-wide universe of skill names, and membership in that universe is exactly what separates a dead pointer from a product name. Count nested archived skills in the universe and keep them out of the inventory count. When a name collides, the TOP-LEVEL archived entry wins, because that is the one a reader would have tried to load.

### 2. Sweep the archives for the claim

Run the same four passes you use on a live tree — strict markers, semantic
variants, the artifact class the claim protects, and the executables — but
expect the strict pass to come back nearly EMPTY. Dormant skills were
written when the finding was not yet known, so they rarely reuse its
terminology; the claim, if it is there at all, is phrased in the archive's
own words.

### 3. Classify a hit by SUBJECT, not by token

This is where archive sweeps are lost. A hit is only the affected claim if
it governs the same ARTIFACT. The same filename suffix names different
artifact classes across skills on one machine:

- an updater's pre-migration backup original (protected by a cleanup gate)
- an application config or launchd plist backup (reclaimable by age)
- a drive-migration backup
- a generic cache or build artifact
- a RAM/heap reclaim target

Before classifying, read the EXACT line and identify what the file acts on.
A disk-cleanup skill's `.bak` handling is not a migration-original rule; a
repair CLI mentioned in a diagnostic reference (`doctor --fix`) is not a
cleanup gate; a prose word like "settled" in an animation or music skill is
not a verification field. Two hits on one word are usually two subjects, and
patching the wrong one edits an unrelated skill.

### 4. A negative sweep must be PROVEN, not asserted

"No archived skill carries this claim" is a real, valuable result — but only
when the evidence supports it. Report it with:

- the number of archived skills and files swept,
- the four passes run,
- the classification of every term hit, with the reason it is a different
  subject (not just "not relevant"),
- the before/after hash comparison proving zero archived files changed.

Without the hash comparison, "zero modified" is a claim about your own
carefulness, not a measurement.

### 5. Find the OUTBOUND direction: live instructions naming archived skills

This is where the real work usually is. Enumerate live skills per profile,
enumerate archived skill names per profile, then search live Markdown for
each archived name.

**Filter collisions before counting.** A name appears in both the live tree
and the archive → it is NOT a broken pointer. A name that matches a FILENAME
rather than a skill (`plan.md`), a product name (`FindMy`), or a format
name (`pdf`) is not a pointer. A broad concept scan returns a candidate
count; the genuine defect count is that number after removing duplicates,
live-name collisions, and non-load references. Report the filtered number
and say what you filtered.

**Collision filtering is PER PROFILE, not global.** The same archived name
may be live in one profile and archived in another, so a name that is a
broken pointer in one profile is fine in the next. Filter each profile's
hits against THAT profile's live inventory, and never carry a count from one
profile into another.

**Then apply a STRICT load-instruction filter to get the number you can
report.** A candidate becomes a defect only when the line actually
INSTRUCTS a load: a `skill_view` call, a load/use/invoke/consult verb
applied to the name, a `/skill <name>` command, or a `scripts/` path under
the archived skill. A bare mention — a filename, a product name, a table
entry, a `related_skills` value — is not an instruction and does not count.
A broad concept scan over-reports by several times against this filter, so
filter FIRST, then quote the filtered number and say what you filtered.

### 6. Validate your probe against a known positive BEFORE believing its zero

A detection pattern that enumerates CALL SPELLINGS misses other spellings
of the same instruction. A pattern covering `skill_view(name=…)`,
`load … skill`, and `/skill …` does not match a backticked name
(``Load the `arxiv` skill``) nor a positional call form
(`skill_view("arxiv")`).

**Test the pattern against one instance of the thing you are hunting that
you know is there.** If the known positive does not match, the pattern
cannot be trusted to report a true negative either. A zero from an untested
pattern is an UNKNOWN, not a result — and a false zero here silently ends an
audit that had real defects in it.

The same discipline applies to any checker you write: prove it fires on a
known case before you report that it found none.

**Probe the FORMS, not one spelling of the instruction.** Every reference to
a skill shows up as one of a small set of shapes. Match all of them, or match
the NAME wherever it appears in a load position:

| Form | Example |
|---|---|
| keyword + backticked name | Load the `arxiv` skill |
| keyword + plain name | load the arxiv skill |
| keyword + possessive | the `arxiv` skill's workflow |
| explicit call, keyword arg | `skill_view(name="arxiv")` |
| explicit call, positional | `skill_view("arxiv")` |
| slash command | `/skill arxiv` |
| frontmatter relation | `related_skills: [arxiv]` |

A pattern built on the CALL FORM alone misses the prose forms; a pattern
built on the PROSE form alone misses the explicit calls. Match the skill
NAME in any of these load positions instead, and treat a bare name that is
also a live skill or a plain filename as a collision to filter, not a hit.

**Prove the probe on a synthetic positive before trusting it.** Keep one
hand-written line that MUST match and one that MUST NOT, and run both before
running the probe against the tree. A probe that fires on neither is not
measuring anything; a probe that fires on the negative is not measuring the
right thing. Give each case ONE form and ONE name, and put the name under
test INTO the negative — a negative that never mentions the name silently
passes for a name it never exercised:

```python
# (skill name, line, expected to fire?)
CASES = [
    ("arxiv", "Load the `arxiv` skill for structured paper discovery.", True),
    ("arxiv", '`skill_view("arxiv")`', True),
    ("arxiv", "pip install arxiv", False),
]
```

**Do not put two load forms in one positive.** A fixture like
`'Load the `arxiv` skill ... `skill_view("arxiv")`'` keeps passing after
the prose form breaks, because the call form still fires — which is how a
probe can carry a blind spot through a green self-test.

**Two canonical probes exist, in DIFFERENT profiles — find the one with the
blind spot before patching.** The Markdown probe sits in the default
profile's `note-taking/obsidian-system-audit/references/integrity-probes.md`;
the executable one sits in THIS profile's `hermes-agent-skill-authoring` skill, at
`scripts/probe-archived-skill-references.py`. They are not copies of each
other. Whichever you patch, match the skill NAME in a load position rather
than enumerating call spellings, and keep a positive/negative self-test
beside it so a regression is caught by the script instead of by an audit
that quietly returns zero.

**An executable probe installed in a profile is the one to trust there.** A
profile that ships its own copy is not inheriting the default profile's
verdict: the matcher decides what a defect is, so each profile's copy must
be checked independently and its `--self-test` must pass before its output
is believed. A missing copy is UNCHECKED, never clean.

The Markdown probe's `§2` pattern, in the form it originally shipped,
enumerated CALL SPELLINGS only, so it missed a backticked name and a
positional call and reported a clean tree over a set with real defects.
Match the NAME in a load position instead, and cover every profile's skill
root, not just the default one. Read WHICH copy you are reading: the §2
probe lives in the default profile, so a profile that ships its own copy
may hold an older version OR an already-corrected one.

**Neither probe is trustworthy until you read its matcher, not its
docstring.** The executable probe's own docstring stated that it "matches
the skill NAME in any load position" while its name pattern excluded the
BACKTICK from the preceding-character class — so the single most common
prose form, ``Load the `arxiv` skill``, never matched. Its self-test hid
this: the positive fixture held BOTH the backticked form and a
`skill_view("arxiv")` call, so the second form kept the case passing, and
the negative fixture never mentioned `arxiv` at all, so it proved nothing
about that name. Treat a probe's own description as a claim to be
checked, not a guarantee.

**A name pattern must not exclude the delimiter that frames the name.**
The characters you forbid before a name are meant to reject PATH segments
and longer identifiers — a slash, a hyphen, a word character. A backtick or
a quote frames the name and must be ALLOWED, or the prose form dies.

**One case per form, and the name under test in the negative.** A positive
fixture carrying two load forms masks whichever form stopped being
detected. A negative fixture that does not contain the tested name proves
nothing about that name, and a name that appears nowhere in the negative is
the most dangerous case of all: the probe silently "passes" for a name it
never tested. Write the cases as (name, line, expected) triples so each
name is exercised in both directions.

**A load verb alone is not a load position.** `load the plan`, `read the
arxiv documentation`, and `apply a box blur` put a candidate name beside
a load verb without pointing at a skill. Require skill context NEAR the
mention — the name wrapped in backticks or quotes, or a skill word within
a short window around it — not anywhere on the line.

**A tool noun after the name makes it a command, not a skill.** `plan CLI`,
`github command`, `arxiv tool`, `box binary`, `sketch package`,
`pdf library`, `gh flag`, `spike option`, `probe script`, `config file`,
`module`, `extension`, `API`, `app`, `plugin`, `server`, `function`,
`method`, `class`, `variable`, `parameter` — the noun is the disambiguator,
and one vocabulary names both real skills and ordinary products. Treat a
name immediately followed by one of those nouns as a product reference and
drop it. This is the rule that separates a genuine pointer from the
ordinary English around it; without it a single scan reports every product
mention on the machine and the candidate set cannot be counted.

**REUSE the disambiguation rules in EVERY pointer classifier — do not reimplement a token-shape heuristic.** A classifier that treats "any backticked or bolded single token inside a pointer heading" as a skill-name candidate will report schema terms, filenames, product names and self-references as DEAD, and the count it prints stops being a defect count. The portable rules are the three above — a load verb NEAR the mention, a tool noun AFTER it, and membership in the machine-wide skill-name universe. Port them into each classifier you write, and give each rule a positive AND a negative fixture, because a rule with only a positive fixture passes whether or not it still discriminates.

**A packaged checker that names no load-instruction predicate is a CANDIDATE GENERATOR, and its output must be read as candidates.** A classifier built on a TOKEN SHAPE — "a bolded or backticked single token inside a pointer heading" — cannot tell a genuine load instruction from a schema term, a filename or a product name sitting in the same section, so its DEAD bucket is a list of things to CLASSIFY, not a list of defects to repair. Treat every entry it emits that way until it carries the disambiguation rules above: read the source line, decide the shape, and only then count a defect. Report the defect count separately from the candidate count, because the two are different units and a report that slides between them is claiming a number it never verified.

**A classifier that buckets by profile needs a SELF-REFERENCE exemption.** When a pointer names the enclosing package's own frontmatter `name:`, it is not a cross-package pointer at all. It stays self-referential in profiles that kept the name and becomes unresolvable in profiles that renamed the package, so a rename turns a working self-link into a PARTIAL verdict. Exempt a candidate equal to the enclosing package's own name, or the rename is reported as a defect that no edit should make.

**A probe must discover every profile, not just the one it was pointed at.** `HERMES_HOME` is profile-scoped in a satellite session, so a probe
that walks it literally finds ONE tree and labels it "default". Resolve the
home that owns BOTH `skills/` and `profiles/` and derive the profile list
from there, or the scan silently covers a fraction of the estate.

**An absent `.archive/` root empties the archive-only class; it does not
mean the profile is clean.** A profile that never archived a skill has
zero archived-only names BY CONSTRUCTION, so an archive-only probe reports
it clean while its live tree points at skills that do not exist there at
all. Every profile has a SECOND class — names that exist on the machine
(live or archived in another profile) but are neither live nor archived
HERE — and it needs a machine-wide name universe across all profiles to
detect. An archive-only probe cannot see that class by design.

**A name that is not a skill anywhere is not a dead pointer.** Before
counting a `related_skills` entry as dead, check the machine-wide universe
of actual skill NAMES. Entries like `vllm`, `gguf`, or `excalidraw` are
library and product names that exist as no skill on this machine; calling them dangling pointers inflates the defect set and sends you to
rewrite metadata that was never broken. A real dead pointer names a skill that
exists SOMEWHERE else and is unloadable here.

**Build a probe candidate in a scratch path and install only the version whose self-test passes.** A matcher is a program, and it has versions. Iterate it outside the skill tree, run it under the interpreter that will actually run it (a file under `scripts/` may be invoked with the host's `/usr/bin/python3`, which is older than the venv), and install only a candidate that compiles and passes its self-test. A candidate that fails a positive or a negative case is DISCARDED rather than patched in place under time pressure — a matcher with one wrong exclusion silently drops a whole defect class while its remaining cases still pass, and a rejected candidate left in the skill tree is exactly what the next session installs by mistake.

**Install ONE canonical checker across the whole estate, not a copy per profile.** The MATCHER is what decides what a defect is, and it is the part that drifts. Two profiles holding two different matchers answer "is this tree clean" differently, and the divergence stays invisible until a name is repaired in one profile and re-reported in the other. Write the checker once, self-test it, install that file in every profile, and treat a profile whose copy differs from the canonical one as UNKNOWN until the copy is replaced — never as clean. A profile that has no copy at all is also unknown, not clean.

**Let the tool's candidate manifest be the single source of truth, and label every count by the unit it measures.** Do not keep a second hand-built inventory beside it: one `related_skills` row naming three dead skills is ONE site and THREE dead names, and that same source line appears in both a prose list and a frontmatter list, so two parallel lists double-count one line and the total cannot be pointed at. The manifest fixes the SITES; your classification of each site against its source line fixes which sites are real defects.

### 7. Classify each outbound pointer and repair it

**Classify the SHAPE of the pointer before you call it dead.** A name sitting in a pointer section is a defect only when it is (1) in a load position, (2) a skill name in the machine-wide universe, and (3) unresolvable in the profile the file ships into. Six shapes sit in pointer sections, look like load positions, and are not:

| Shape | Example | Why it is not a dead pointer | What to do |
|---|---|---|---|
| A CATEGORY DIRECTORY | a pointer to a category folder such as `mlops/models/`, which holds only `DESCRIPTION.md` and no `SKILL.md` | The loader indexes `SKILL.md` files, so a directory is not loadable by name — but the category is a real grouping | Repoint to the live skill inside the category that covers the job |
| A LOCAL FILE | `references/citation-workflow.md` | A file pointer resolves against the package's own file set, not the skill namespace | Verify the file exists; if it does, the pointer is live. OPTIONAL: that row's path is an example, not a shipped file |
| A FRONTMATTER SCHEMA TERM | `related_skills`, `tags`, `metadata.hermes.tags` | These are the vocabulary of the format being documented, not skill names | Leave them; a sweep that extracts bare tokens hits them |
| A PRODUCT OR TOOL NAME | `gws` beside `/usr/local/bin/gws` | A name that is no skill anywhere on the machine is a product reference | Leave it |
| A HISTORICAL MENTION | "This skill supersedes `ml-paper-writing`" | A supersession note records a rename that already happened — there is nothing to load | Leave the sentence; repoint only if it still instructs a load |
| An INSTALL TARGET | `skill_manage("install", "qmd")` for a skill that is upstream-available but not installed | An install instruction is not a load instruction; the name is real and simply not present yet | Mark the row optional; deleting it loses a working recipe |

A SELF-REFERENCE is a seventh shape: a package naming its own `SKILL.md` in its own `## See also` is not a cross-package pointer, and a rename elsewhere turns it into a PARTIAL verdict that is a rename artefact, not a defect.

**Instrument the classifier to print each candidate's SOURCE FILE and HEADING, then read the candidates in that context.** A candidate list of bare names cannot be classified — "diagramming" is a dead pointer in one section and a category directory in another, and the same token means different things in a `## Related Skills` table than in a `## 12. Related Skill` prose list. Wrap the classifier's candidate extractor so every hit carries the file and the heading it came from; that turns a list of unexplained tokens into a list of places to read. Two things follow from it: the headings tell you which entries sit in a POINTER section at all (an entry under a non-pointer heading was never a candidate), and the file tells you whether the same token appears in several places with different meanings. Do this BEFORE editing — a candidate whose source you have not read is a candidate you cannot classify.

**Repoint a category directory to the skill INSIDE it, not to the directory.** The description of the category's own skill is the disambiguator — a row promising "Jupyter live kernel" points at the category that contains `jupyter-live-kernel/SKILL.md`, and a row promising architecture diagrams and Excalidraw figures points at the one live skill whose sections cover both. Check the candidate's actual sections before claiming equivalence.

For each surviving pointer, resolve the replacement against THAT PROFILE's
live inventory — the same job may be live in one profile and archived in
another.

**Resolve the repair per profile, and never reuse one replacement string across profiles.** The same source sentence can be a live pointer in one profile and a broken one in the next, because the profiles' live trees differ — a name that is a live skill in one tree is absent from another that never received it. A shared replacement set therefore fixes one profile and breaks another. Repair each profile's copy against that profile's own inventory, and say so in the report when one source line needed DIFFERENT text in different profiles.

| Situation | Action |
|---|---|
| A live skill does the same job in this profile | Repoint to it, using the name THIS profile uses |
| A live skill covers only part of the job | Repoint that part; rewrite the rest operationally |
| No live equivalent exists | Rewrite the instruction as the operational procedure — never "load the archived skill" |
| The archived skill owned a PROCESS (a workflow, a review sequence) that the live skill only partly covers | Do not claim the live skill owns it. Rewrite the steps inline, or state the gap in the report as an open decision |
| The pointer names a SCRIPT path under the archived skill | Repoint to the file that actually exists — script ownership moved with the skill, so the archived path is broken even where the skill name still resolves |
| The pointer is CONDITIONAL ("if your install has `X`") | Not a defect — it never asserts the skill is present in this profile. Leave it alone |
| The dead name's CONTENT was absorbed into a different live skill | Repoint to the FILE or SECTION inside the skill that now holds the content — not to the dead name, and not to the neighbour's entry point |

Verify job equivalence before you claim it. "Similar title" is not
equivalence: a context-packing/delegation skill does not own a two-stage
spec-compliance-then-quality review workflow just because both spawn
subagents. Read the live candidate's scope statement and its actual
sections; if it does not cover the job, treat the pointer as having no
live equivalent and rewrite it operationally.

**A dead name whose CONTENT still lives elsewhere is a pointer to a FILE, not to a skill.** When a skill is folded into a neighbour, the material that taught the workflow survives as a reference file or a named section inside that neighbour — the surviving text is the repair target, and the dead name is only the handle that no longer resolves. Find where the content went BEFORE choosing the repair: a pointer to a skill that became a section is fixed by naming the owning skill AND the section inside it, and a pointer to a skill whose material moved into a reference file is fixed by naming that file relative to its owner. Repointing to the neighbour skill's NAME alone is not the fix — it loads the neighbour's entry point and loses the specific material the original pointer was pointing at.

**Discover EVERY live copy of a skill name, not one.** The loader scans
`SKILL.md` files, and two of them can carry the SAME `name:` — a stale
top-level duplicate beside the categorised original is common after a copy,
and both answer to the name. Find duplicates by reading every `SKILL.md` in
the live tree for its frontmatter `name:`, and repair each one. A `name:` in
an ordinary reference file is not a second loadable skill; the loader does
not index those.

### 8. Frontmatter `related_skills` is a SEPARATE defect class

Dead names in a `related_skills` list are metadata, not instructions: the
runtime parses the field for cross-linking, and a dead entry produces a
dangling suggestion rather than a broken instruction. Inventory it
separately from the prose pointers and decide its scope explicitly —
bundling it into a prose-pointer count is how a remediation report ends up
claiming a number it never verified.

**Report frontmatter defects by SOURCE SITE and by NAME, separately.** One row listing three dead skills is a single edit that removes three dangling suggestions, so a count of rows and a count of names are different answers to different questions — and that same frontmatter line is also visible to a prose-oriented scan, so the two counts overlap unless each is labelled with its unit.

When you do repair them, replace each dead name with a skill that is LIVE
IN THAT PROFILE — the same job is often archived in one profile and live in
another, and a replacement list copied across profiles reintroduces the
dangling entry it was meant to remove. A profile whose replacement set is
empty takes an empty list, not a borrowed name.

**Pick the replacement by JOB COVERAGE, and let the successor announce
itself.** A replacement is a skill whose own scope covers the dead name's
job, not merely a skill that resolves — a name that resolves but does the
adjacent job is a broken pointer that the loader cannot see. Three signals
find the right successor without guessing: the candidate's own DESCRIPTION
may state that it consolidates the obsolete identities; the live skill's
body may carry a section named for the retired name; and the retired name
may survive only as a directory while the loadable identity lives in the
frontmatter. Search the LIVE inventory for the dead name's own tokens in
those three places before falling back to a title match.

**The replacement value is the frontmatter `name:`, NEVER the directory
basename.** A package's directory and its `name:` routinely differ — a
directory can carry a short family name while the loadable identity is
qualified (`mlops/models/audiocraft` loads as `audiocraft-audio-generation`).
Writing the directory basename into `related_skills` produces an entry
that resolves nowhere. Take the replacement from the candidate's
frontmatter `name:`, and assert it resolves in the target profile before
writing it.

**A dead name whose content ABSORBED into a live skill is a POINTER TO THE
ABSORBING SKILL, and the absorbing skill's own text is the evidence.** When
a live skill's description or body names the retired identity — a
consolidation skill that says it folds two former skills into one — that
sentence IS the mapping, and it outranks any title similarity. Record the
old→new pair in the change note so the next editor does not restore the
retired name.

**A package's TARGET PROFILES are the profiles that HOLD it, not the roots the checker was pointed at.** The rule above says an entry must resolve live in every target profile; it does not say which profiles are targets, and that gap is where a multi-profile audit goes wrong. Derive the set PER PACKAGE, from the profiles whose tree actually contains that package's directory. Then resolve within that set:

| Distribution of the package | Target set | Resolution rule |
|---|---|---|
| Identical bytes in N profiles | all N | ONE group — the entry must resolve in EVERY member, because one file serves them all |
| Byte-identical in some, divergent in others | the divergent profile resolves alone | each divergent copy is judged against ITS OWN profile's inventory |
| Present in one profile only | that one | judged against that profile alone: an entry must resolve IN THAT PROFILE, so a name live only in a profile that does NOT hold the package IS a dead entry here, and an entry that resolves in the holding profile is not a defect even if it resolves nowhere else |

This is the same byte-identity rule the MERGE path already applies
(`references/cross-profile-skill-sync.md`); the audit path must apply it too,
or it over-reports. A checker that resolves every package against every
supplied root invents targets the package was never installed in, and its
findings split into genuine defects and false positives.

**The false-positive half is the DANGEROUS half.** A false positive points
at an entry that resolves perfectly well in the profile that holds the
package, so "repairing" it replaces a working cross-link with an empty list
or a wrong name — the audit destroys the thing it was sent to protect. Sort
the raw findings into genuine and false before touching anything, and
re-derive the count under the corrected scope.

**A raw finding count is not a defect count until its SCOPE is derived.**
When a checker's scope is looser than the rule it claims to enforce, quote
BOTH numbers and label each by what it measures — the raw count the tool
printed, and the corrected count the scope implies. A request that names a
count is answered against the corrected number, with the decomposition
shown; the raw number is evidence of the tool's behaviour, not of the
estate's defects.

**Give a scope-aware checker the scope cases in its OWN self-test.** A
self-test covering only the single-profile case passes a checker that
mis-handles groups. Cover all three rows of the table above: a package
present in one profile (an entry that resolves in NO profile holding it must be
reported, and one that resolves in the profile that DOES hold it must not be),
identical copies in three profiles (one verdict for the group), and divergent
copies (each judged on its own inventory). And filter the checker's aggregate output to the FINDING CODE
you are repairing before quoting a number — a whole-tree error total is not
the count of one defect class.

**A CLEAN ESTATE proves ABSENCE, not SENSITIVITY — and after you change a
checker's semantics the two become indistinguishable.** A checker that
reports zero findings on a repaired tree prints exactly what a checker that
has gone BLIND prints, so a clean run cannot certify the repair. The proof
is a controlled NEGATIVE CONTROL: plant a defect you know is dead on a COPY
of the tree, confirm the checker reports it, and confirm the LIVE trees'
digests are unchanged. Run it on copies, never on the estate — a planted
defect left in a live tree is a defect another session will read as real.

**A synthetic fixture that disagrees with the checker is a SUSPECT FIXTURE
first.** Two ways this bites, and both look like a checker bug: an
EXPECTATION INVERTED (the fixture asserts a name live only in a profile
that does NOT hold the package must be ignored, when the correct verdict is
that it must be REPORTED, because the reader holding that package cannot
load the name), and a fixture whose PREMISE IS FALSE (the case names a
helper that lives in a DIFFERENT profile than the case claims, so the case
is dead for an unrelated reason). Before changing the checker, check the
fixture's own premise — is the named helper actually live in the profile the
fixture puts it in? — and then check the checker's own assertions, which
are the behaviour the prose is supposed to describe. A fixture that names a
helper in the wrong profile is a broken fixture, and "fixing" the checker to
satisfy it would blind the checker.

**A negative control needs the SCOPE cases, not just one planted defect.**
One injected dead entry proves the checker still fires; it does not prove
the scope rules still hold. Plant in all three shapes the scope table
governs — identical copies (one group verdict), a divergent copy (judged
alone), and a package held by one profile — and assert each expected
verdict, including the cases that must NOT be reported. A control that only
plants the positive case passes a checker that reports everything.

**The control's TARGET must DECLARE the field under test.** `scripts/negative-control-frontmatter.py --root DIR --package REL/SKILL.md` plants a dead `related_skills` entry, so the target package must actually CARRY a `related_skills` list — a package with no such list yields a "no related_skills list found" result, plants nothing, and verifies nothing while still reading as a clean run. Choose a sibling that declares the field, and treat a target with nothing to plant as a MIS-CHOSEN TARGET rather than a pass.

The packaged frontmatter checker is where this scope is implemented: its
`--root` list names the PROFILES, and each package's target set is derived
from which of those profiles actually hold it — never from the list as a
whole.

### 9. Repair under the house rules, then verify

**`scripts/audit-skill-pointers.py` is a CANDIDATE GENERATOR until it carries the disambiguation rules, so its DEAD bucket is not a defect list.** It classifies by token shape — a bolded or backticked single token inside a pointer heading — and reports every schema term, filename, product name and self-reference it finds there. Run it to find CANDIDATES, then read each candidate's source line and apply the shape table in §7 before counting or editing a defect. Its RESOLVED/PARTIAL/DEAD verdicts answer "does this name resolve in every profile?", which is a different question from "is this a pointer at all", and only the second one decides whether an edit is warranted. Tightening the script to carry the load-instruction predicate, the universe test and the self-reference exemption is the durable fix; until it does, a session that treats its DEAD count as the defect count will "repair" prose that was never broken.

Apply the standard propagation rules — patch the sentence that misled, keep
the file's own voice, portable paths only (name the owning skill and the
file relative to it, never an absolute profile path), and never point a
reader at a skill that does not exist in their profile.

Verification battery for this class of work:

- every repaired pointer resolves in the profile it was repaired for,
- the repaired probe reports zero genuine broken pointers,
- the archive hash baseline is UNCHANGED (the archive phase does not edit
  archives),
- the live trees that were not repaired are unchanged,
- the count you report equals the count you can point at,
- a NEGATIVE CONTROL proves the repaired checker still DETECTS: a known-dead
  entry planted on a copy of the tree is reported, the scope cases still give
  their expected verdicts, and the live trees' digests are unchanged. A clean
  run alone cannot certify a repair to a checker whose semantics you changed.

**Run mechanics live beside this file.** Installing one canonical checker
across several profiles, reconciling a concurrent writer that edits the same
file mid-run, keeping a long estate scan inside the run's time budget, and
proving the estate afterwards: `references/archive-integrity-repair-run.md`.


## Pitfalls

- **An archived skill is not a live skill.** Nothing loads it by name.
  Report an archived counterpart as absent from the live tree and repair the
  live instruction; patching the archive leaves the reader with a file no
  session can reach.

- **The archive's job may be entirely different.** A dormant disk-cleanup
  skill governs caches, application removal and drive migration; a dormant
  version-verification skill governs package, config and plist upkeep. Only
  the claim about the updater's protected artifacts is in scope, and neither
  archive makes it.

- **A false zero ends the audit.** The canonical probe for live→archived
  references missed the two most common spellings and reported a clean tree
  over a set with dozens of real defects. Test the probe on a known
  positive first.

- **A broad scan's number is not the defect count.** Filter name
  collisions, filename lookalikes, product names, and duplicates before
  quoting a number, and say what you filtered.

- **"Byte-identical" is not "current".** A file that was once identical
  across profiles drifts when one profile's copy is corrected. Compare by
  CONTENT against the profile that owns the method; importing an
  intermediate copy propagates the stale version forward.

- **A script path is owned by the skill, not by the prose.** When a skill is
  archived, the scripts it owned move with the live skill that absorbed the
  job, and the old path breaks in EVERY profile — including profiles where
  the skill name still resolves.

- **Do not let the archive phase mutate live operational state.** The audit
  is read-only with respect to the product under discussion; verify its
  state is unchanged at the end rather than assuming the audit was
  side-effect-free.

- **A nested skill directory inside an archive is not a separate archived
  skill.** Count top-level directories holding a `SKILL.md`.

- **The method reference's own examples are probe hits.** The pattern table
  and the positive fixture that document the broken spellings live in a live
  Markdown file and match the probe like any other candidate. Exclude the
  spec from the repair set — "repairing" it deletes the rule that explains
  the defect.

- **A profile with no `.archive/` root is normal — and it is not the small
  job.** A profile that never archived a skill cannot have archived-only
  names; treat the missing root as an empty archive, not a failed inventory
  step. The absent-from-live class does not shrink with it: that profile
  loses ONE detector and keeps every other defect, so its live tree can
  carry MORE broken pointers than a profile with a full archive.

- **An audit that produced a scoped plan but no edits is unfinished.** The
  repair is the deliverable; a candidate inventory with a plan attached is
  an intermediate artifact, and reporting it as the result hands back work
  the user still has to ask for.

- **A batch that aborts mid-way leaves a HALF-APPLIED tree.** An
  assertion-guarded batch fails fast on the first mismatched string, but
  every edit BEFORE that failure is already written to disk. The failure
  message names only the site that stopped the batch; the edits that never
  ran are invisible in it. Make the batch IDEMPOTENT — skip a replacement
  whose new text is already present — so a resumed run applies only the
  remainder, and let the verification sweep catch the gap. Here a batch
  that stopped on one profile's file left another profile's pointers
  unrepaired while the reported count still looked complete.

- **A frontmatter `description` containing `: ` breaks the whole block.**
  Unquoted, `description: ... Auth: use the Hermes token` parses as a
  mapping and the YAML fails to load, so the skill loses its frontmatter
  entirely. Quote any description that carries a colon, and re-parse the
  YAML of every file you touched — a green text diff is not a valid
  frontmatter.

- **A residual hit must be classified at PARAGRAPH granularity, not line
  granularity.** The qualifier that makes a pointer legitimate often sits
  on the NEXT line — "this skill is archived and not loadable by name"
  wraps under the line that names it — so a line-level filter reports
  correct prose as an unrepaired pointer. Group each hit with the
  surrounding paragraph before counting it, and treat a hit whose
  paragraph carries an explicit archived/not-loadable statement as
  already-correct wording.

- **Four different counts measure four different things — never quote one
  as another.** Replacement occurrences, removed lines naming an
  archived-only skill, changed line-pairs, and touched files are four
  separate measurements of the same repair, and a report that slides
  between them is claiming a number it never verified. Label every
  number with what it measures.

- **When the request NAMES a count, that count is the spine of the
  deliverable.** "Repair the 44 pointer sites" makes 44 the unit of the
  answer: report the delivered set against it, and if the repair
  legitimately ran wider — a related frontmatter fix, a directly
  related pointer in the same file — give the expansion its OWN
  separately-measured number and say which files carry it. The user's
  number and yours are two different claims; merging them hides the
  delta and forces the reader to guess whether the scope was met.

- **Persist the EDIT PLAN as an artifact before a long repair run.**
  Write each intended change out as (file, exact old string, exact new
  string) before touching the tree, and apply it with assertion-guarded
  replacements that fail loudly on a mismatch. Two reasons: a long run
  can be cut off part-way, and the plan on disk is what the next turn
  reads to resume without re-deriving the classification; and the
  exact-string form makes a stale plan DETECTABLE (the guard fails)
  rather than silently corrupting a file that already changed. Back up
  every target first, so a failed guard can be reconciled against the
  backup instead of against a half-edited tree.

- **A plan built from a HAND-DERIVED classification can be superseded by
  the tool's own manifest — re-derive before you edit.** A scan you
  built by hand and a checker you wrote can disagree about the same
  lines, and the two counts overlap because one line can be both a
  prose pointer and a frontmatter entry. When the checker's candidate
  list disagrees with your hand inventory, treat the CHECKER'S LIST as
  the site inventory and your classification as the defect judgement —
  do not carry both counts forward as if they measured the same thing.

- **A prose split and a frontmatter split of the same defect set OVERLAP;
  they are not additive.** One source line can be both a prose pointer and
  a `related_skills` entry, so summing the two splits double-counts it,
  and a sum that lands one away from the manifest's total is the symptom,
  not a rounding detail. The manifest's per-site total is the site count;
  the splits are VIEWS over it. Label each split by the unit it measures
  and never add two units together.

- **A parser over the tool's OWN report that returns zero is a parser
  bug, not a clean tree.** When you re-read a probe's output to drive the
  repair, the report format is whatever the tool emits — a parser written
  against an ASSUMED format matches nothing and yields zero candidates
  over a report you know is full. Print the raw lines and read the format
  off them before concluding the report is empty. A zero from a parser
  you have not run against a report you know is non-empty is an UNKNOWN.

- **A probe's DEFAULT scope, and the scope value NAMES it accepts, differ
  between installed copies — so a bare run is not comparable across
  profiles.** One copy may default to the archive-only class while another
  defaults to all, and the same concept may be spelled `absent` in one and
  `absent-from-live` in the other. The consequence is the same either way:
  a run that scans only the archived-only class reports zero candidates for
  a profile whose defects are all absent-from-live, and that zero reads as
  a clean tree. Pass the scope EXPLICITLY on every run, print the scope the
  run used, and quote it beside the count — a candidate count without its
  scope is not a result. A copy that names its scope values differently is
  a divergent matcher even when both copies pass their own self-test.

- **The scope a probe prints is part of its output contract.** A run that
  reports candidates without saying which class it scanned leaves the
  reader to assume the widest scope. Print `scope: <value>` in the run
  header, and treat a probe that omits it as a probe whose zero cannot be
  interpreted.

- **Bound the investigation so the edit phase is reachable in the same
  session.** Read-only probing competes with the edits for the same
  session budget, and a session that ends with a complete plan and zero
  edits has delivered nothing. Once the manifest is classified, stop
  reading and start editing: persist the (file, exact old string, exact
  new string) plan to disk, then apply it. Context-gathering past that
  point changes nothing about the edits.

  **CLASSIFICATION can eat the budget just as probing does — batch it, do
  not investigate one candidate at a time.** The expensive part of a
  pointer sweep is reading each candidate in context, and doing that one
  candidate per tool call spends the whole budget on triage. Instrument
  the classifier to emit each candidate's source file and heading (see
  the classification section above), then read ALL the candidates in ONE
  batched pass and write the verdicts down. A session that classifies
  every candidate perfectly and applies nothing has still failed the
  task, and the triage was not the deliverable.

- **Verify the canonical checker across profiles by HASH, and replace
  divergent copies rather than patching each one in place.** Two
  installed copies can both run and both pass their own self-test, and
  they still classify the estate differently. Compare the installed file's
  digest against the canonical one; when they differ, overwrite with the
  canonical bytes — editing each copy separately reproduces the split you
  were trying to remove.

- **A BATCH THAT ABORTS ON A REPORTING BUG HAS ALREADY WRITTEN ITS EDITS.**
  A guarded batch that fails in the SUMMARY loop, not the edit loop, leaves
  every earlier edit on disk and makes the run look like it did nothing.
  Separate the mutation phase from the reporting phase: write the report from
  the collected records, never from the records you are still appending to,
  and make the report print the applied count from the edit log rather than
  re-deriving it. Then verify by re-reading the FILES, not by trusting the
  run's own summary.

- **A PROBE THAT NAMES A FILE IN A TOOL NOUN SLOT IS NOT A SKILL POINTER.**
  A `related_skills` entry that is a library, package, product, or tool name
  (`vllm`, `excalidraw`, `esm.sh`, `kanban-worker`) is not a dead pointer
  unless that name exists as a SKILL somewhere on the machine. Classify such
  entries against the machine-wide skill-name universe: names in the
  universe that are absent from the local live tree are defects; names
  outside the universe are not, and counting them inflates the defect set.

- **TWO LIVE COPIES OF ONE SKILL NAME ARE A LOADER AMBIGUITY, NOT COSMETIC
  DUPLICATION.** The loader refuses to guess between two same-tier `SKILL.md`
  files that carry the same `name:`: it returns an "ambiguous skill name" error
  and the skill becomes unloadable BY BARE NAME. Identical copies may resolve
  by luck (one wins), but the moment the two copies differ by a byte the
  ambiguity is live. Repair the duplicate by MERGING — port the unique content
  of the copy you are removing into the survivor, then delete the stale one —
  and keep the categorised original, because a top-level duplicate beside a
  categorised skill is the normal shape of this damage. Verify with
  `skill_view("<name>")`, not with a file count.

- **A YAML BLOCK-LIST `related_skills` ENTRY IS INVISIBLE TO A LINE-BASED
  SCANNER.** The inline form `related_skills: [a, b]` is one line and any
  regex over that line sees it; the block form puts each name on its own
  `- name` line, where nothing on that line says it belongs to a
  `related_skills` key. A scanner that only looks at lines therefore reports
  a clean tree over a file whose dead pointer is real. Parse the frontmatter
  STRUCTURALLY — find the key, then take the list items under it — and give
  that path its own self-test fixture, because a fixture asserted through the
  line-based path tests the wrong function and passes while the defect stays
  invisible.
