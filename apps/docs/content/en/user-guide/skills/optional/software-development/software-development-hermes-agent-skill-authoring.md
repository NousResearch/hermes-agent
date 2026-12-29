---
title: "Hermes Agent Skill Authoring — Author in-repo SKILL.md files: frontmatter and structure"
sidebar_label: "Hermes Agent Skill Authoring"
description: "Author in-repo SKILL.md files: frontmatter and structure"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Hermes Agent Skill Authoring

Author in-repo SKILL.md files: frontmatter and structure.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/software-development/hermes-agent-skill-authoring` |
| Path | `optional-skills/software-development/hermes-agent-skill-authoring` |
| Version | `2.0.0` |
| Author | Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `skills`, `authoring`, `hermes-agent`, `conventions`, `skill-md` |
| Related skills | [`requesting-code-review`](../../bundled/software-development/software-development-requesting-code-review.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Authoring Hermes-Agent Skills (in-repo)

## Overview

There are two places a SKILL.md can live:

1. **User-local:** `~/.hermes/skills/<maybe-category>/<name>/SKILL.md` — personal, not shared. Created via `skill_manage(action='create')`.
2. **In-repo (this skill is about this case):** `skills/<category>/<name>/SKILL.md` or `optional-skills/<category>/<name>/SKILL.md` inside the hermes-agent repo — committed, shipped with the package. Use `write_file` + `git add`. `skill_manage(action='create')` does NOT target this tree.

In-repo skills must meet the repo's **hardline authoring standards** (see AGENTS.md, "Skill authoring standards (HARDLINE)" — that section is the source of truth; this skill is the operational walkthrough). Reviewers reject PRs that violate them, so meeting them up front is cheaper than a salvage pass later.

## When to Use

- User asks you to add a skill "in this branch / repo / commit"
- You're committing a reusable workflow that should ship with hermes-agent
- You're editing an existing skill under `skills/` or `optional-skills/` (use `patch` for small edits, `write_file` for rewrites; `skill_manage` still works for patch on in-repo skills, but not for `create`)
- Don't use for: personal skills in `~/.hermes/skills/` (just use `skill_manage`)

## Decide the Tier First: Bundled vs Optional

- **Bundled (`skills/<category>/`)** — daily-driver behavior, broadly useful across many user types, low footprint. Hard bar: you can say "a user will load this in 5+ sessions per month" with a straight face.
- **Optional (`optional-skills/<category>/`)** — niche, vertical-specific (blockchain, gaming, finance, one app), recurring-job/task skills, or anything heavy. Installed via `hermes skills install official/<category>/<skill>`.

**When in doubt, optional.** Promoting later is easy; demoting is churn. "Would be useful to anyone who ever needs this" is an optional-tier argument, not a bundled one.

Pick the category by what the tool IS, not what it feels like (an AI-agent CLI goes in `autonomous-ai-agents/` even if it "feels productivity"). Confirm existing categories with `search_files(pattern='*', target='files', path='skills')` and don't invent new top-level categories casually.

**No router / index / hub skills.** A skill whose core content is a routing table pointing at sibling skills adds an indirection hop and duplicates the siblings' own `When to Use` triggers. If the skill would be empty without "load skill X instead" pointers, don't write it — the catalog and each sibling's triggers already do that job.

## Required Frontmatter

Validator source of truth: `tools/skill_manager_tool.py::_validate_frontmatter`. Validator hard requirements:

- Starts with `---` as the first bytes (no leading blank line).
- Closes with `\n---\n` before the body.
- Parses as a YAML mapping.
- `name` field present.
- `description` field present (validator ceiling 1024 chars — but see the repo hardline below, which is much stricter).
- Non-empty body after the closing `---`.

Repo-standard shape (all fields expected, even where the validator doesn't enforce them):

```yaml
---
name: my-skill-name               # lowercase, hyphens, ≤64 chars (MAX_NAME_LENGTH)
description: Concise capability statement, under sixty chars.
version: 0.1.0                    # semver; new skills start at 0.1.0
author: Real Name (github-handle), Hermes Agent
license: MIT
platforms: [linux, macos, windows]   # audit, don't guess — see Platform Gating
metadata:
  hermes:
    tags: [Short, Descriptive, Tags]
    related_skills: [other-in-repo-skill]
---
```

### `description` rules (HARDLINE — the validator's 1024 is NOT the standard)

- **≤ 60 characters.** One sentence. Ends with a period.
- State the capability, not the implementation, and don't repeat the skill name or its category name (the index prints the category above the skill).
- No marketing words ("powerful", "comprehensive", "seamless", "advanced").
- 60 is the width the system prompt skill index shows; `skill_manage` rejects a new or changed description over it, and the index clips a longer legacy one at a word boundary.
- If the description contains a `:`, wrap it in double quotes or YAML parses it as a mapping and the docs generator crashes. Quotes don't count toward the 60.

Good: `Track named companies for material news with cited digests.`
Bad: `Use when a user asks to monitor named competitors or companies for product launches, pricing changes, funding, ...` (240 chars — rejected in review)

### `author` rules

- Credit the **human first**, then "Hermes Agent" as secondary collaborator: `Ben Barclay (benbarclay), Hermes Agent`.
- Never `author: Hermes Agent` alone for contributed skills — credit the human, not the tool, even (especially) when an agent drafted the text.
- Maintainer-authored skills: `Teknium (teknium1), Hermes Agent`.

### `related_skills` rules

- Every entry must resolve to an existing **in-repo** skill in the same tree state as your PR. Do not reference skills that were only planned, live in another PR, or exist only in `~/.hermes/skills/`.
- Verify each entry: `search_files(pattern='<name>', target='files', path='skills')` (and `optional-skills/`).
- An entry names a LOADABLE skill, so it must resolve to a `SKILL.md`. A `name:` in an ordinary `references/*.md` is not a skill and will not resolve — the loader indexes `SKILL.md` files only.
- The runtime reads BOTH forms — inline `related_skills: [a, b]` and the YAML block list — so an unresolvable name is a dead entry whichever form you wrote it in. Pick the form your tree's checkers can read: a block list hides its entries from any checker that parses only the inline form, so verify block-list entries structurally.
- **An entry that resolves in the REPO can still be dead in a PROFILE.** The in-repo rule above governs the repo tree; a skill that is also installed profile-locally gets its `related_skills` resolved against THAT profile's live tree, where the named skill may be archived-only or absent — producing a dangling suggestion in exactly the profiles that need the skill most. When a skill ships to several profiles, every entry must resolve to a skill LIVE in EVERY target profile; where no such name exists, an EMPTY list is the correct value, and the reason belongs in the commit message so the next editor does not "repair" it back to a dead name.
- **The EMPTY list is the LAST resort, not the default.** Build the candidate set as an INTERSECTION — names that resolve to a loadable `SKILL.md` in the tree you ship into (search BOTH `skills/` and `optional-skills/`) AND that are live in EVERY target profile — then fill from that intersection. The two sets pull in opposite directions for a profile-local skill: the in-repo candidates can be archived-only in one profile, and the profile-wide candidates can be absent from the tree you are shipping into. When the intersection is empty, `[]` is correct and the reason is recorded.
- **Adopting an UPSTREAM frontmatter imports UPSTREAM's `related_skills`, so re-filter the adopted list.** Upstream's entries are written against upstream's tree: a name upstream has since DROPPED is dead in your tree even though it still resolves in every profile, and a name upstream added may be live in the repo but archived-only in a target profile. Re-run the intersection over the ADOPTED list and record every entry you removed — otherwise the adoption silently reintroduces the dead-pointer defect the reconciliation set out to fix.
- **A package's TARGET PROFILES are the profiles that HOLD it, not the roots the auditor was given.** The `live in EVERY target profile` rule above constrains the ENTRIES; it does not define the target set. Derive that set per package from which profiles actually contain it, then resolve within it: identical copies shipped to several profiles form ONE group whose every member must resolve, while divergent copies resolve independently against their own profile's inventory. A checker that resolves each package against every supplied root invents targets the package was never installed in, and its findings split into genuine defects and false positives — the false positives are the dangerous half, because each one points at an entry that resolves fine in the profile that holds the package, so repairing it replaces a working cross-link with an empty list. Fix the checker's semantics and RE-COUNT before quoting a number, and report the raw count and the corrected count separately, each labelled by what it measures. Depth: `references/archive-integrity-audit.md` §8.

- **The REPO tree is a FOURTH universe, not another profile.** A name that is dead in every profile can be LIVE in the repo, because the repo ships optional packages the profiles never installed — so a profile-scoped repair is not automatically a repo defect, and porting it upstream DELETES a working cross-link while every profile still looks correct. Audit the repo tree as ONE root (the repo root): passing `skills/` and `optional-skills/` as two roots invents a target profile per root, so the run reports findings the one-root run does not. Before changing an entry for the repo, re-resolve it against the repo's own inventory and preserve upstream's value where the repo resolves it — "the local copy is empty" is not evidence the repo entry is wrong. The repo's own gate may live in `tests/` rather than in `tools/`, and the repo's gate and the loader do not use the same key (directory names vs frontmatter `name:`), so check both. A name inside a fenced YAML EXAMPLE is not a live entry and must never be "repaired". Procedure: `references/porting-changes-upstream.md`.

### Cross-skill pointer hygiene

A skill that names another skill by `name:` creates a pointer the runtime resolves at load time, and a `name:` collision between two `SKILL.md` files makes BOTH unloadable. The audit that finds dead pointers, duplicate `name:` collisions, and the checkers that prove a tree clean live in THIS package's own `references/` and `scripts/` — read `references/archive-integrity-audit.md` and `references/archive-integrity-repair-run.md`, and run `scripts/check-skill-name-collisions.py` — before shipping a skill whose frontmatter or prose names another skill, and before writing a new scanner over your own tree.

To prove a tree free of ambiguous names, run this package's `scripts/check-skill-name-collisions.py --self-test` first, then the same script against your tree — it drives the loader's own resolution, so it catches the legacy flat `<name>.md` form a `SKILL.md` census cannot see. A checker you invoke from a sibling's path is a pointer like any other: resolve it against the profile you are actually in before you trust the run.

To audit the frontmatter of a whole tree in ONE pass, run this package's `scripts/audit-skill-frontmatter.py --root DIR [--root DIR ...] [--repo DIR]` — it reports, per live package, the description's length / sentence shape / trailing period / marketing wording / colon-quoting, the `related_skills` shape and whether each entry resolves in-repo AND is live in every profile that HOLDS that package, and the `platforms` list against the platform evidence in the package body. Pass one `--root` per PROFILE, and let the checker derive each package's target set from which of those profiles actually contain it — a checker that resolves every package against every supplied root invents targets the package was never installed in, and its DEAD count then over-reports: an entry that resolves fine in the profile holding the package is reported as broken, and "repairing" it replaces a working cross-link with an empty list. Identical copies shipped to several profiles form ONE group whose every member must resolve; divergent copies resolve independently against their own profile's inventory. `--self-test` proves its own decisions. Reach for it instead of hand-rolling a per-package frontmatter probe — a hand-rolled probe is re-derived for every package and is the read-only work that exhausts a sweep's budget.

To audit the OTHER pointer surface — the skill names in PROSE pointer sections — run this package's `scripts/audit-skill-pointers.py --profile-root DIR [--profile-root DIR ...] [--skill NAME]`. It scopes itself to the sections that actually carry pointers (`## Complementary Skills`, `## See Also`, `## Related Skills`) and reports each entry as RESOLVED (live in every profile), PARTIAL (live in some but not all) or DEAD (live in none). Metadata pointers and prose pointers are DIFFERENT defect classes, so the two audits do not overlap: `audit-skill-frontmatter.py` checks the frontmatter `related_skills` list, `audit-skill-pointers.py` checks the prose sections the frontmatter audit cannot see. **After you change a CHECKER's semantics, a clean estate is not evidence the checker still works** — a scope fix and a scope fix that blinded the checker print the same zero. Prove detection with a negative control: `scripts/negative-control-frontmatter.py --self-test` plants known-dead entries on a COPY of the tree, asserts each scope case still gives its expected verdict (including the cases that must NOT be reported), and asserts the live trees' digests are unchanged; the same script takes `--root DIR --package REL/SKILL.md` to plant a defect in one package across real profiles. **A test fixture that contradicts the checker is a SUSPECT FIXTURE before it is a checker bug** — check whether the fixture's premise holds (is the named helper live in the profile the fixture puts it in?) and read the checker's own assertions before changing the checker, because making a checker satisfy a broken fixture blinds it. **A DEAD entry is a CANDIDATE, not a verdict** — a pointer section can legitimately carry a method name, a package name or a parameter name, so read the section and classify each candidate before editing. The classes are enumerable and each has its own repair: a CATEGORY DIRECTORY name (the loader indexes `SKILL.md` files, so a folder carrying only `DESCRIPTION.md` is not loadable under its own name — repoint to the live skill INSIDE it that covers the same job); a local reference FILE (resolve it against the package's own file set — if it exists, it is a file pointer, not a dead skill pointer); a frontmatter SCHEMA field (`related_skills`, `tags`, `metadata.hermes.tags`); a PRODUCT or TOOL name (a name that is no skill anywhere on the machine is not a dead pointer); a bare HISTORICAL mention ("this skill supersedes `X`" — the content was absorbed); a SELF-reference (the package naming its own `SKILL.md`); an INSTALL target (`skill_manage("install", "X")` — an upstream/hub skill, installable on demand, not a load pointer, and not to be described as currently available). Only a name that exists as a SKILL somewhere and is unloadable HERE is a genuine dead pointer; the classification table and the per-class repair are in `references/archive-integrity-audit.md`. The dead-name universe is wider than "live in one profile but not the others": a pointer can name a skill that resolves to nothing anywhere, because upstream renamed it and the estate now calls it something else, and that break is invisible to a sweep built from the per-profile name sets alone. **Where upstream renamed the target, REPOINT to the live name rather than deleting the line** — the line's advice is still true of the skill under its new name, and removing it loses a working cross-reference.

**A skill that names a SIBLING's script must ship that script itself, or make the instruction conditional.** A pointer like "run the `hermes-agent` skill's `scripts/check-skill-name-collisions.py`" (OPTIONAL: the quoted example names a sibling that need not be installed) resolves in the repo and in any profile that holds the sibling — and BREAKS in every profile where that sibling is archived-only or absent, because an archived skill is not loadable by name. The same applies to a pointer into a sibling's `references/`. Ship the tool inside your own package (own `scripts/`, own `references/`) and point at the local path, or phrase the instruction conditionally ("if the `hermes-agent` skill is installed, its `scripts/…` provides this") so no profile is given an instruction it cannot follow. A skill intended for profile-local install is going to land where its siblings are not.

**A "Complementary Skills" / "See Also" list is a POINTER SET, and its entries are resolved names — not labels.** Each entry names a skill the reader is expected to load, so the name must be the LIVE name of a skill that resolves in the tree the package ships into. Two defects recur here, and both arrive with an upstream adoption. (1) The name is STALE: upstream renamed the skill, so upstream's own list carries a name that resolves to nothing anywhere. (2) The name is DEAD: it names a skill that exists in no live tree at all. **Repoint to the live name; do not delete the line** — the advice the line carries is still true of the skill under its new name, and removing it loses a working cross-reference. Sweep for these by checking each entry's literal token against the live inventory, and SCOPE the sweep to the sections that carry pointers: a whole-package scan for bold tokens flags every method name, parameter name and product name as a false positive, and the false positives bury the one real break.

**A skill that TEACHES pointer hygiene must itself PASS the hygiene it teaches.** Resolve every sibling pointer your own prose names against your OWN package's file set first. A skill that tells the reader to keep their pointers local while shipping a sibling-only pointer is the counterexample the reader will copy — and the sibling's own checker, run against your package, is the mechanical test.

**A skill that serves BOTH an in-repo tree and profile-local trees has TWO resolution contexts.** A pointer that resolves in the repo — where the sibling IS a sibling — can be dead in a profile, where the same sibling may be archived-only or absent, because an archived skill is not loadable by name. The in-repo pointer being valid is NOT evidence the profile-local pointer is; treat the profile-local tree as the stricter context and make the instruction hold there. The same applies to a `related_skills` entry: it must resolve to a skill LIVE in EVERY target profile, and where no such name exists an EMPTY list is the correct value.

The merge case — several profiles holding DIFFERENT generations of one skill, merged into identical bytes everywhere — is procedure in `references/cross-profile-skill-sync.md`, which ships in this package. That reference also carries the ADJUDICATION case (a tree already byte-identical across every profile but diverging from upstream), the UPSTREAM-GENERATION reconciliation case (dating an installed copy against older upstream revisions by BODY EQUALITY, recovering a DROPPED upstream package from its drop commit's parent, keeping the installed identity when upstream renamed the skill, and adjudicating per FIELD because a package can match upstream byte-for-byte and still predate the house standard, and proving a SCRIPT SWAP with a DIFFERENTIAL test because the installed copy can be a broken local variant upstream has since fixed), the audit-scope discipline that keeps an adjudication from consuming the session's whole budget, the sync/curator facts that decide whether a locally-modified package needs protecting at all, and the mechanics of applying an estate-wide edit from ONE standalone script (the interpreter and managed-venv path the loader and ledger imports need, the ledger append that swallows its own failure, and rebuilding a plan from the backup when a post-write step fails). `scripts/diff-installed-vs-upstream.py` is its upstream-side probe: it resolves a skill's upstream path by frontmatter name, tries a candidate revision and then a drop commit's parent, and reports the file-set delta plus a bounded per-file diff. The LOADER half of the battery — does the package still resolve by name, are its linked files present, is every supporting file inside the loader's own size caps, are the bytes identical across profiles — is `scripts/check-skill-loader-readiness.py`: run `scripts/check-skill-loader-readiness.py --self-test` once, then the same script with `--profile` per target profile and `--skill` for each package you touched. It derives the size caps from the loader's own source rather than hardcoding a threshold, so it never invents failures the loader does not have. **Run THAT script for the loader half of the battery; do not hand-roll a sweep in scratch.** A hand-rolled sweep has to guess the threshold, and a guessed threshold manufactures failures that arrive multiplied by the profile count — which reads as a widespread regression in a tree where nothing regressed. The failure then tempts a destructive "fix" (chunking or trimming content the task never asked about) aimed at files that were never in violation.

**A loader sweep must not MERGE the load question with the write question.** "Does this package load and serve its files?" and "could `skill_manage` rewrite these files?" are different questions with different verdicts — the cap semantics for both are in *Size Limits* below. A sweep that merges them reports inherited state as a defect. **An over-cap supporting file inherited from upstream is state to REPORT, not to fix** — chunking it destroys upstream content to satisfy a constraint the running package does not violate, and the file was not yours to restructure. Restoring a skill whose identity a dormant archived copy still owns is `references/archive-restore-collision.md` — also in this package.

Per-field detail, the three loader lookup strategies, and how to classify a not-found identifier: `references/frontmatter-standards.md`.

**Porting a change INTO the upstream repo is its own job, and the local repair set is not the port set.** The repo tree, the branch state and the repo's gates decide what may land; a detached checkout is not a branch, so branch from `origin/main` rather than from the commit you happen to be sitting on, measure the divergence before staging, stage by path so unrelated lockfile churn stays out, and check push permission and fork state before promising a PR. **The repo's gates are THREE LAYERS, not one list, and they do not check the same things** — a clean pre-commit only proves the lint jobs passed, while the pre-push hook and CI run the stricter code-health ratchet (per-function complexity, no blind `except Exception`, a `timeout=` on every subprocess) that the linter never sees; run each layer yourself before calling the branch done. Procedure, gate inventory and git mechanics: `references/porting-changes-upstream.md`.

## Platform Gating: audit, don't trust

`platforms:` gates loading by host OS. Set it from what the skill's prose and scripts actually invoke:

| Skill uses only… | `platforms:` |
|---|---|
| Hermes tools + stdlib Python + cross-platform CLIs | `[linux, macos, windows]` |
| bash pipelines, `grep`/`awk`/`sed` chains, heredocs | `[linux, macos]` |
| `osascript`, `defaults`, `pmset` | `[macos]` |
| `apt`/`systemctl`/`/proc` | `[linux]` |

**Audit the INSTALLED tree's own content, not the upstream copy's field.** A local package can carry content the upstream copy does not — extra reference sets, platform-specific guides — so an upstream list copied verbatim can gate working guidance OFF. When the upstream copy declares a narrower list than the local tree's prose supports, the local content wins and the field is widened to match.

**A MISSING `platforms:` is not a platform statement.** The loader treats an absent list as matching every OS, so omitting the field leaves the gate undeclared rather than narrowed — it hides the audit instead of performing it. Write the audited list explicitly.

**An upstream list can be NARROWER than the installed tree's content, and widening it is the correct fix — not a divergence to preserve.** The upstream copy's field describes the upstream package; the installed package is a different artifact that may carry platform-specific guidance the upstream copy does not. When the installed tree documents or scripts a platform the upstream list omits, that platform belongs in the installed package's own list. Check the installed tree's actual content for platform mentions before adopting an upstream field verbatim.

**A skill that carries Windows guidance and lists only POSIX platforms is gated OFF on Windows, where its guidance is most needed.** The gate cuts both ways: an omitted platform is undeclared, and an omitted platform in the LIST is excluded. Audit the list against the content the package actually ships, not against the platforms its author happened to test on.

<!-- no-tmp: ok — names the anti-pattern skill authors must avoid -->
POSIX-only signals to search for in `scripts/`: `fcntl`, `termios`, `pty`, `os.fork`, `os.killpg`, `signal.SIGKILL`, `os.kill(pid, 0)` liveness checks, hardcoded `/tmp` `/proc` `/etc`. Default posture: fix cross-platform first (`tempfile.gettempdir()`, `pathlib.Path`, `psutil.pid_exists`); gate narrower only when the dependency is genuinely platform-bound, and say why in `## Pitfalls`.

## Size Limits

- Full SKILL.md: ≤ 100,000 chars enforced (`MAX_SKILL_CONTENT_CHARS`), but target **~100 lines for a simple skill, ~200 for a complex one**. Peer skills sit at 8-14k chars.
- Bulky or branch-specific material goes in `references/*.md`, `templates/`, or `scripts/` — pointed to from SKILL.md, not inlined.
- **A supporting file carries the SAME 100,000-char cap AND a separate 1 MiB byte cap** (`MAX_SKILL_FILE_BYTES`), so one over either limit can never be written through the managed path again. For Markdown the CHAR cap binds FIRST: a file at 810k chars is well under the byte cap and still unwritable. Measure BOTH before planning.
- **An oversized supporting file is CHUNKED, not trimmed** — split it into a numbered chunk set on the package's own authoritative page boundaries, prove the chunks reconstruct the original byte-for-byte, point an index at them, and remove the monolith. A trim loses prose; a chunk set loses nothing. Procedure: `references/chunking-an-oversized-reference.md`.
- **A generated doc dump's page HEADINGS come in TWO defects, and they need DIFFERENT resolvers.** POLLUTED: the heading is a code fragment (`os.environ["X"] = "1"`) — repair the LABELS only, resolving titles from the package's own canonical page index, then the sibling document's H1 titles, then manual overrides written from the page body. STALE: the heading is a well-formed title the upstream has since RENAMED (`Docker` → `Install Unsloth via Docker`) — substitute the upstream entry's exact title; basename matching is only the FIRST tier, a redirect target shared by a whole page family carries no per-page signal, and the resulting map must be asserted as a BIJECTION onto distinct current URLs. Never title-case an anchor slug — the slug has already lost "Hugging Face" / "GGUF" / "vLLM". Substitute a title as a WHOLE element, never as a substring — one title can contain another. A package can ship two document sets whose title universes differ, so scope a canonical-title assertion to the titles the map covers and assert the change as an exact SET TRANSITION, not a subset relation. Changing a label must not move a boundary or touch chunk content. Procedure: `references/chunking-an-oversized-reference.md`.
- **A package's PAGE INDEX is a THIRD surface, and it drifts separately from the chunk headers.** A packaged doc set usually ships a standalone index file (one entry per page: title + URL + description) ALONGSIDE the chunk set. Chunk headers and the index are separate files with separate edit histories, so a header-only title fix leaves the index still pointing at the OLD titles and OLD paths — the package then advertises two different vocabularies for the same page. When a title fix lands, sweep the index too: it is the file a human or agent actually reads to find a page. Its entries carry THREE independently-drifting fields, and all three need the same treatment:
  - **Title** → the canonical upstream title (same map as the headers).
  - **URL** → the canonical upstream path. Old paths often 307-redirect to the new ones, so they still RESOLVE — a stale path is not caught by a link check, only by comparing against the canonical map. Rebuild the path from the canonical URL, keeping the file's own path convention (e.g. a site-root-relative `/path` vs an absolute URL) rather than mixing forms.
  - **Description** → the upstream page's current one-line summary. Descriptions drift on their own schedule (upstream rewords them), so refresh from the LIVE page body — extract the first prose paragraph after the H1 — not from a cached catalogue. When upstream publishes NO summary, the local text is CURATED rather than inherited — and it still needs validation, because a curated description that carries heading syntax (`### Some Title`) is a leaked sub-heading lifted from the page body, not a summary. Validate curated descriptions against the live page's first PROSE line, skipping the page's blockquote preamble, code blocks and table rows — a preamble blockquote extracted as "the first paragraph" makes every comparison misfire. Then use the package's OWN curated set as the oracle: when every curated description but one equals its page's first prose line, the outlier is the defect and the byte-exact replacement is already computed.
  Verify all three per entry: every title in the canonical set, every path equal to that title's canonical URL, every description non-empty where upstream has one. Then confirm the index's title set EQUALS the chunk headers' title set — that identity is the check that catches a partial sweep. Index files are standalone: they are NOT part of a chunk reconstruction, so they are exempt from the byte-exact source-rebuild requirement even while the chunk set must still rebuild exactly.
- **In a page index, a title-like string in the DESCRIPTION slot is prose, not a title.** An index entry has two positions: the link LABEL (the page title) and the text after the colon (a summary). Only the LABEL participates in the title-set check. A link embedded in a description (`[short-label](https://github.com/NousResearch/hermes-agent/blob/main/optional-skills/software-development/hermes-agent-skill-authoring/…/page.md)`) is part of the upstream text, which is usually byte-identical to upstream's summary — rewriting it to the canonical title alters upstream-supplied prose and breaks the byte-identical check. Classify by POSITION before comparing strings: a whole-file "does this contain a stale title?" scan reports ordinary words in prose as defects and leads to false repairs. The index file's OWN structural headings (`# Unsloth Documentation`) name the FILE, not a page — exclude them from the title-set equality or the check fails on a non-defect.
- **A curated page index may be a deliberate SUBSET of upstream's page list.** An upstream catalogue can carry hundreds of nested bullets while the packaged index carries a curated few dozen chosen for lookup. A count mismatch is not a defect, and expanding the local index to mirror upstream's list is a content decision the owner did not ask for — repair the entries that exist (titles, paths, descriptions), keep the index concise, and report the subset with its size so the next session does not "fix" it.
- **A dump can carry its OWN index INSIDE the body, and then the body IS the index — so the labels-only rule does not apply.** A `llms.txt`-style dump marks each section with a `## Heading` line followed by a `**URL:** doc#anchor` line; that PAIR is one self-referential index entry. When the request is to fix that index, the body is what must change, in BOTH halves. The scope rules that keep inherited prose byte-identical govern prose, not this pair — a heading that upstream has RENAMED is a stale label, and its marker is a derived field that must follow. Distinguish the two cases by asking whether the surface is an index the package EXPOSES or prose the package INHERITS.
- **Prove an anchor/slug rule empirically against EVERY marker before regenerating anchors, and read a partial match as DISPROVEN.** A naive GitHub-style slug scores LOW against real dumps (73/136) because upstream often preserves punctuation, while lowercase + spaces→dashes matches 136/136 — including `tutorials:-how-to-fine-tune-&-run-llms` and `!pip-install-huggingface_hub-hf_transfer`. Never regenerate anchors from an assumed rule: derive the rule from the shipped set, assert no new anchor collides with an existing heading slug or another new anchor, and treat the marker as MECHANICALLY DERIVED from its heading so a rename obliges a marker rewrite.
- **Once the body carries the mutation, the reconstruction target becomes the TRANSFORMED source, not the pristine one.** Build the transformed baseline by applying the exact title+anchor map to the pristine text, rebuild every chunk from THAT, and assert the chunks reconstruct it byte-for-byte — plus line-count-unchanged (a rename is line-local, so every chunk's line range and provenance header stay valid) and changed-lines == mapped pairs × 2 (one heading line, one marker line each).
- **Classify EVERY occurrence of a stale title before replacing any of them.** A stale string appearing as a `**Contents:**` TOC bullet names a SIBLING SECTION of that page, not the page entry; other heading levels and plain prose are inherited content. A whole-word occurrence COUNT is not a scope — the occurrence CLASS is, and replacing the wrong class corrupts a TOC.
- **A rename re-points relative `](#slug)` links when slugs are shared across heading levels.** Which element a relative link resolves to is positional — the first slug wins — so renaming `## Docker` to `## Install Unsloth via Docker` silently changes where `](#docker)` lands, and renaming the only slug-`docker` heading breaks the link. Inventory every relative target and every heading sharing that slug, then decide each link explicitly.
- **Triage a post-write failure as WRITE-vs-COMPARATOR before rolling back.** A failed reconstruction after a write is not proof the write is wrong: run the SAME comparator against the PRISTINE baseline. Sound-on-pristine ⇒ the write is at fault, roll back from the backup and re-apply. Fails-on-pristine ⇒ the comparator is wrong, fix it and re-verify the write in place. Rolling back a correct write because the comparator mis-stripped a separator discards good work and reopens the original defect.
- **Check whether the requested "same fix" is even NEEDED before building one — a sibling document set may already be clean.** A user asking for the same repair on a second set names an INTENT, not a defect list: prove the scope first by diffing the live header-title set against the canonical set, then STOP if they already match. Two false moves to avoid. (1) Inventing a mutation to mirror the sibling — the earlier set's defect class may not exist in the sibling at all. (2) Treating the sibling's BODY headings as its header titles — a fragment-level set's code lines live in the BODY, but a page-level set's headings are already upstream H1s, so the sibling's titles are clean even though its inherited body still carries the OLD titles. Match the two sets by comparing HEADER title slots, then confirm no code-fragment string from the sibling's map appears among them. A clean sibling is a legitimate, reportable outcome — say so with the proof rather than manufacturing work.
- **Verify canonical titles against LIVE upstream, not a cached catalogue.** A cached title snapshot is only as fresh as its fetch; re-fetch each page's H1 concurrently and compare. The live parent `llms.txt` may be a section INDEX, not the page list — enumerate the section `llms.txt` files or fetch pages directly. A stale-but-consistent cache silently validates a map that upstream has since renamed, so the drift check must run against the live source. Note that a sibling artefact (e.g. `llms-full.txt`) can be Cloudflare-blocked while the others serve fine; a 403 on one fetch is not evidence the titles changed.
- **A docs package can ship a FRAGMENT-level set alongside a PAGE-level one, and the two need DIFFERENT resolvers.** A page-level set has one H1 per page; a fragment-level set is sliced at the source's own `##` headings, so its headings are SECTION headings and many are code lines. Segment a fragment-level set at its `**URL:**` markers, not its headings. Resolve each fragment's owner page from that page's `**Contents:**` TOC block plus n-gram containment against the cached upstream bodies — token overlap ties on shared boilerplate and names no owner. A code-line fragment gets a SECTION label naming what its body DOES, never the owner page's H1, and such a label need not appear in the upstream catalogue at all. Scope the mutation to the fragments that SURFACE in chunk headers; body-only fragments stay verbatim. Procedure: `references/chunking-an-oversized-reference.md`.
- **AUTHOR the replacement-label map to disk BEFORE the wide evidence sweep, not after.** Evidence gathering for a fragmented docs set is unbounded — catalogue checks, owner matching, body reads — and can exhaust the tool-iteration budget with the write never reached. Derive the candidate labels from the fragment's own body first, persist them as a map, then spend the remaining iterations proving them; the map is both the assertion input and the resume point.
- **The parity floor is provable, so count it instead of chasing a PASS that cannot exist.** The propagation checker's fence model is a toggle, so an ODD visible-fence total in the source forces at least one odd chunk per document no matter where you cut. One odd chunk is the floor; hitting it is a proof. What you CAN control is the collateral: an odd chunk swallows the headings that follow its unclosed opener, so end chunks right after a fence closer. Score boundaries with a DP over (odd chunks, swallowed headings, chunk count) minimised lexicographically, and derive the cost by IMPORTING the checker's own `fence_report`/`duplicate_h2` — a hand-rolled copy of that model silently optimises the wrong quantity.
- Don't expect the model to inline-write parsers or non-trivial logic every call — ship a helper script in `scripts/` and reference it by path. `scripts/verify-chunk-reconstruction.py` rebuilds a chunk set from its source, strips the header and exactly ONE separator newline, and reports a per-chunk delta table plus a DIAGNOSIS line that names the cause (a delta equal to the chunk count is the separator bug, not content loss). Run it against the PRISTINE source and against the TRANSFORMED baseline with the same command — the script is source-agnostic.
- **A SKILL.md already near the ceiling CANNOT be patched.** `skill_manage` refuses the write when the RESULT would exceed `MAX_SKILL_CONTENT_CHARS`, so adding one rule to a 98k-char skill fails until room exists. Buy the room in the SAME operation: compress prose a `references/` file already carries (keep the rule, drop the worked example and the duplicated restatement), or delete a section whose detail is duplicated elsewhere. Then apply the addition in that same batch — a separate compression pass first is one more session's worth of work for nothing. Measure the headroom before writing (`100_000 - len(content)`), because the refusal only surfaces at write time.
- **The cap is checked PER OPERATION, so order the batch net-negative FIRST.** A batch whose LAST operation buys the room still fails on its FIRST operation, and the whole batch rolls back. Put the trimming operation first and the addition second.
- **The same skill in another profile can sit at a different size — measure the COPY you are editing.** Each profile holds its own `SKILL.md` and they diverge as edits land in one tree and not the others.
- **The cap is a WRITE-path guard, not a load-path one.** An over-cap SKILL.md still loads by bare name and still serves every `references/` file, so over-cap is a management problem, not a broken skill — do not spend a session "repairing" one. It does mean `skill_manage` can never write that file again: the escape hatch is editing the file directly (`write_file`/`patch` on the skill path), after which you still owe a load check (`skill_view("<name>")`), because that file is no longer under the tool's guard.
- **The same is true of a SUPPORTING file, and it decides what a size warning MEANS.** The loader imposes NO size cap on a `references/` file — it serves an over-cap one normally, and the loader's own readiness report says so. The caps bind only on the MANAGED WRITE path. So "does this package load and serve its files?" and "could `skill_manage` rewrite these files?" are two questions with two verdicts, and a sweep that merges them turns inherited state into a defect report. **An over-cap supporting file you did not author is state to REPORT, not to fix** — chunking it destroys upstream content to satisfy a constraint the running package does not violate.
- **A `references/` file needs NO index pointer to be reachable.** The loader walks the skill's `references/` directory, so `skill_view(name, file_path=...)` finds a file whether or not SKILL.md names it — the pointer buys DISCOVERABILITY, not reachability. That makes moving depth OUT of a near-cap SKILL.md the cheapest room-maker: the content goes to a reference, and the pointer is a nice-to-have you add only if the file still has room.
- **A request to trim a SCOPE (other profiles, other trees) names a scope, not a skill.** Scan every live `SKILL.md` in that scope for the cap before deciding what to trim — the over-cap file is often a DIFFERENT skill, and the skill under discussion may be absent there, archived-only, or a different generation. A sibling generation is not your trim target: judge it on its own numbers and never copy your trimmed text into it. `scripts/skill-estate-scan.py` does the scan.
- **Check upstream before designing the split.** An installed skill can be an OLDER layout than the hermes-agent source tree now ships, and upstream may already have solved the over-cap problem by moving a huge inline catalog into `references/`. Look first, adopt upstream's split when it is a superset, and keep the installed copy's own frontmatter so the tree stays diverged from the sync manifest.
- **Trim by MOVING depth out — never by deleting unique prose.** Size the candidates FENCE-AWARE (a `#` line inside a code block is not a heading), then split each candidate into DUPLICATED prose (already carried elsewhere — may be dropped) and UNIQUE prose (found nowhere — must MOVE to a reference). Trim a coherent SET of sections and land with real headroom, not three characters under the cap. `scripts/skill-size-report.py` prints the fence-aware sizes, the dup/unique split, and the candidate destination files.
- **The destination reference must already exist.** Move depth into an existing topical reference that covers the topic; one new `references/` file per trimmed section turns the skill into a per-session dump, which is the shape to avoid.
- **Apply the trim as an exact, assertion-guarded replacement.** Build the new body in memory, assert the source hash, the region anchors, the final char count, the stale text's absence, and that everything outside the replaced span is unchanged — then write once. Scope removal assertions to the EXACT stale text; DERIVE count assertions from the source, never guess them.
- **Prove every removed claim kept a home — and sweep mechanically, not only the claims you remembered.** A hand-written claim list covers what you thought of; the claims you did not are exactly the ones a trim drops silently (a file path, a threshold, a tag shape). Probe each removed line's distinctive tokens against the skill's CURRENT pool: `scripts/skill-trim-loss-probe.py <skill-dir> --baseline <pre-trim SKILL.md>`. Classify every candidate — a candidate you cannot classify is a candidate you have not checked.
- **A trim in one profile does not propagate, and re-running it against a sibling is usually wrong.** The two copies are different documents: the sibling may lack a reference the source has, may have one the source lacks, and may already carry the CORRECTED form of a paragraph the source still has stale. Read the sibling's own text and reference set before reusing any part of the first trim, re-derive every assertion from the sibling's bytes, and verify each copy in its OWN profile (`skill_view` shows only the active profile's).
- **Separate pre-existing checker failures from your own.** Run the same checker against a staged copy of the pre-change tree and compare the failure sets: identical failures are baseline noise, new failures are yours.

Procedure, the per-operation batch rule, the fence-aware measurement, the dup/unique split, the assertion-guarded replacement, the per-claim provenance probe, the mechanical token sweep, scope-vs-skill targeting, upstream-layout adoption, the losslessness proof for a wholesale region move, cross-profile trim propagation, and the bundled-skill sync trap: `references/trimming-an-oversized-skill.md`.

Chunking an oversized `references/` file, byte-exact reconstruction by character offsets, chunk headers and the pointer index, repairing POLLUTED and STALE page labels in that index (a stale title is a LINEAGE problem — evidence tiers, shared-redirect blindness, bijection check), repairing labels in a FRAGMENT-level set (segment at URL markers, owner by n-gram containment, section labels vs page H1s, header-facing scope, line-map vs char-offset indexing), the propagation checker's naive fence/duplicate-heading model (a FAIL on a split file can be inherited from the source — stage the pre-split file as the baseline), the in-body index surface (a `## heading` + `**URL:**` marker pair whose renames regenerate the marker anchor, re-point relative `](#slug)` links, and re-point the reconstruction target at the transformed source), and auditing a standalone page index file (label vs description positions, curated-description validation via the package's own curated set, joining to upstream by canonical path rather than string equality, subset-vs-upstream, and the loader check that covers the file the byte-exact rebuild exempts): `references/chunking-an-oversized-reference.md`.

## Body Structure (modern section order)

```
# <Skill> Skill
2-3 sentence intro: what it does, what it doesn't do, dependency stance.

## When to Use          — bulleted triggers (+ "Don't use for:" counter-triggers)
## Prerequisites        — exact env vars, installs, API key sourcing
## How to Run           — canonical invocation through the `terminal` tool
## Quick Reference      — flat command list, no narration
## Procedure            — numbered steps, each with a checkable completion criterion
## Pitfalls             — known limits, things that look broken but aren't
## Verification         — how to prove the skill worked
```

Not every section applies to every skill (a pure-procedure task skill may have no Quick Reference), but When to Use + actionable body + Pitfalls + Verification are the minimum. Cut marketing intros, "Setup Check" no-ops, and re-explanations of env vars already in Prerequisites.

### Reference Hermes tools, not raw shell

When the skill needs a capability, name the proper Hermes tool in backticks: `terminal`, `read_file`, `write_file`, `patch`, `search_files`, `web_search`, `web_extract`, `browser_exec`, `vision_analyze`, `delegate_task`, `cronjob`. Do NOT name shell utilities the agent already has wrapped (`grep` → `search_files`, `cat` → `read_file`, `sed`/`awk` → `patch`, `find`/`ls` → `search_files target='files'`). A CLI-wrapper skill should frame invocations as `terminal(command="{tool} ...", timeout=...)` — bare shell prose ("run `foo --version`") is a review-blocking non-conformance. If the skill depends on an MCP server, name it and document setup in Prerequisites.

### Never use machine-local paths

Write repo-relative paths (`skills/...`, `tools/skill_manager_tool.py`). A `/home/<you>/...` path baked into a committed skill breaks for every other user and is an instant review flag.

**A repo-relative path is not automatically a correct one — VERIFY it exists in the tree you ship into.** The failure mode is a path that was correct when the line was written and is now stale: the repo moved a script (`website/scripts/generate-skill-docs.py` → `apps/docs/scripts/generate-skill-docs.py`), and the skill kept naming the old location, so every session that follows the instruction runs a command that is not there. Before committing a path, confirm the file exists in the tree you are editing: `search_files(pattern='<basename>', target='files', path='<the directory you named>')`. When upstream's own copy of the same skill names a different path, upstream is the reference — a divergence between your copy and the canonical one is the signal that your copy is the stale half.

## Writing Quality Principles

A skill exists to make the agent's process more predictable — the agent reliably follows the same useful discipline.

1. **Optimize for process predictability.** If a line does not change behavior, cut it.
2. **Choose the right context load.** The description is paid for every turn; details go in the body or linked references.
3. **End steps with completion criteria.** Checkable and, when it matters, exhaustive: "every modified file accounted for" beats "summarize changes."
4. **Co-locate rules with the concept they govern.**
5. **Use strong leading words** ("tight loop," "root cause," "regression test") over long repeated explanations.
6. **Prune duplication and no-ops.** "Be careful" and "use best practices" don't change model behavior — replace with a checkable criterion or delete.

## Tests and Docs (required for repo skills)

1. **Tests** live at `tests/skills/test_<skill>_skill.py` — stdlib + pytest + `unittest.mock` only, no live network. Run via `scripts/run_tests.sh tests/skills/test_<skill>_skill.py -q`. (The generic `tests/tools/test_skill_manager_tool.py` passing proves nothing about YOUR skill.)
2. **Docs regen:** run `python apps/docs/scripts/generate-skill-docs.py`, then apply scope discipline — the generator rewrites EVERY auto-gen page. `git checkout --` everything that isn't yours; the final diff must show only your SKILL.md, your one per-skill docs page, a one-line catalog row, and a one-line `apps/docs/src/lib/navigation-data.ts` insertion (verify with `search_files(pattern='<your-slug>', path='apps/docs/src/lib/navigation-data.ts')` — exactly one hit, or the page is an orphan).
3. **`.env.example`** (only if the skill needs new env vars): one clearly delimited commented block; touch nothing else in the file.

## Workflow

1. **Survey peers** in the target category with `search_files(target='files')` and read 2-3 peer SKILL.md files to match tone and structure. Prefer extending an existing skill over creating a narrow sibling.
2. **Decide tier and category** (see above). When in doubt, optional — and ask before pushing rather than defaulting.
3. **Draft** with `write_file` to `skills/<category>/<name>/SKILL.md` (or `optional-skills/...`).
4. **Validate locally**:
   ```python
   import re, pathlib
   from ruamel.yaml import YAML
   content = pathlib.Path("skills/<category>/<name>/SKILL.md").read_text()
   assert content.startswith("---")
   m = re.search(r'\n---\s*\n', content[3:])
   fm = YAML(typ="safe").load(content[3:m.start()+3])
   assert "name" in fm and "description" in fm
   assert len(fm["description"]) <= 60, f"description {len(fm['description'])} chars — hardline is 60"
   assert fm["description"].endswith(".")
   assert "platforms" in fm
   assert len(content) <= 100_000
   ```
   Also verify every `related_skills` entry exists in-repo.
5. **Add tests + regen docs** (previous section).
6. **Git add + commit** on the active branch; open a PR.
7. **Note:** the CURRENT session's skill loader is cached — `skill_view` / `skills_list` will not see the new skill until a new session. This is expected, not a bug.

## Editing Existing In-Repo Skills

- **Small fix:** `skill_manage(action='patch', ...)` works on in-repo skills, as does `patch`.
- **Major rewrite:** `write_file` the whole SKILL.md.
- **Supporting files:** `write_file` to `references/`, `templates/`, or `scripts/` under the skill dir.
- **Always commit** — in-repo skills are source, not runtime state. Re-run the docs generator when frontmatter changed.

## Common Pitfalls

1. **Using `skill_manage(action='create')` for an in-repo skill.** It writes to `~/.hermes/skills/`, not the repo tree. Use `write_file`.
2. **Trusting the validator's limits as the standard.** The validator allows 1024-char descriptions; review rejects anything over 60. The validator doesn't check `platforms:`, author format, tests, or docs — review does.
3. **`author: Hermes Agent` on a contributed skill.** Credit the human first.
4. **Leading whitespace before `---`.** Validation fails on any leading blank line or BOM.
5. **Description too generic or trigger buried past char 57.**
6. **`related_skills` pointing at skills that don't exist in-repo** (user-local, planned, or in a sibling PR).
7. **Duplicating a peer.** Survey the category first; extend rather than sibling.
8. **Skipping the docs generator or pushing its unrelated drift.** Both directions are wrong: no regen = orphan skill with no docs page; blind regen = a ballooned diff full of other skills' drift.
9. **Expecting the current session to see the new skill.** The loader is initialized at session start.
10. **Letting skills accumulate sediment.** When adding a rule, remove the old wording it replaces.
11. **Assuming the name in your frontmatter is unique.** Two `SKILL.md` files can carry the SAME `name:` — a categorised copy plus a stale top-level duplicate — and the loader discovers both, so both answer to the name and a fix applied to one leaves the other stale. Before shipping, list every `SKILL.md` in the tree and its frontmatter `name:`, and collapse duplicates to one. A `name:` in a `references/*.md` file is harmless: only `SKILL.md` participates in discovery.
    - **Same-tier duplicates make the name UNLOADABLE, not merely redundant.** The loader refuses to guess between two `SKILL.md` files that share a tier and a `name:` — it raises an "ambiguous skill name" error, so `skill_view("<name>")` fails and the skill cannot be loaded by bare name at all. Byte-identical copies may still resolve (one wins by path depth), which is exactly why the breakage hides: it surfaces only after a repair edits one copy and the two diverge by a byte.
    - **Consolidate by MERGING, never by picking.** Neither copy is guaranteed to be a superset — each can carry rules the other lacks — so port the unique content of the copy you are removing into the SURVIVOR before deleting it, keeping the categorised original (a top-level duplicate beside a categorised skill is the usual shape). Back up both copies first, then prove the result with `skill_view("<name>")`; a file count does not prove the loader can resolve the name.
    - **The loader has THREE lookup strategies, and a `SKILL.md` census covers only one.** The third collects a LEGACY FLAT `<anywhere>/<name>.md`, which carries no `SKILL.md` so it never appears in a skill list or a `name:` census, yet makes the name unloadable when it differs by a byte from a real skill of that name beside it. Check that form separately, and classify a `not found` identifier — archive-only, sibling-profile-only, or not a skill at all — before counting it as a defect.
    - **A self-colliding category descriptor is not a duplicate skill.** A `DESCRIPTION.md` in every category folder collides with itself; no skill carries that name, and consolidating it would break the prompt index for no gain.
12. **Patching a skill whose text you only read in an earlier turn.** `skill_manage` requires a fresh `skill_view` of the exact target in the current context; content quoted in the transcript does not satisfy the guard and the write is refused. Reload the target, then write once — and for a supporting file, reload that exact `file_path`.
13. **Carrying a documented procedure forward without checking the code that enforces it.** A recipe can outlive the guard that refuses it: the terminal tool's lifecycle guard refuses a supervised gateway self-restart, yet a skill can still recommend the `launchctl kickstart` recipe that guard blocks. Before you preserve, relocate, or extend a procedure, check the enforcing code for the command it names and read the sibling skill that owns the current procedure — a contradicting recommendation there is the signal that the text you are moving is the stale half of the pair. Never carry a stale recipe into a reference as current guidance; rewrite it against the code that actually runs. When you DELETE a recipe the code refuses, record WHY in the reference — a bare deletion leaves the next session free to reinstate it from memory.
14. **Editing a shipped skill in place — check whether sync will keep your edit, and WHICH tier it ships in.** Skills that ship with the package are re-synced against a manifest that records an origin content hash per skill: a tree matching that hash is treated as pristine and gets overwritten on the next sync, while a tree that already diverges is treated as user-modified and kept. If the hashes match, the next sync can discard your edit — keep the change in a form that survives it. **The trap is not limited to the bundled tier:** an OPTIONAL-tier skill is recorded in the same manifest with the same origin-hash semantics, so `optional-skills/` edits are just as discardable. And a skill name listed in the profile's suppression list is one the curator has already withheld — expect it to be ABSENT from that profile's live tree and ARCHIVED rather than missing, so look for it under the profile's `.archive/` before concluding it was never installed.
15. **A sibling-only pointer inside your OWN prose.** "Run the `X` skill's `scripts/y.py`" is a pointer, and it breaks in every profile where `X` is archived-only or absent — including the profile you are writing the skill for. Ship the tool in your own package and point at the local path, or phrase it conditionally ("if the `X` skill is installed, its `scripts/…` provides this"). A skill that teaches pointer hygiene must itself pass it: resolve every sibling pointer you name against your own package's file set, and run the sibling's own checker against your package.
16. **A skill with NO usage record is not a curator-archive candidate.** Curator management is OPT-IN — automatic transitions touch only records flagged curator-managed (`created_by == "agent"`, or `agent_created`) — so a long-unused skill whose record carries neither is never auto-archived, however long it sits. Read the record's flag before adding suppression metadata to "protect" it, and re-check that flag if the curator's behaviour ever seems to change.
17. **A bulk estate task that gathers ALL evidence before ANY write delivers NOTHING when the budget runs out.** When a request spans many independent packages, each one's evidence → edit → ledger → verify sequence must COMPLETE before the next one's evidence begins — an unwritten plan is worth nothing, and the finished items are only the ones already written. Fix the candidate edit set for the whole estate first (so the evidence budget is known), then work package by package, persisting each package's plan to disk so a cutoff leaves a resumable manifest rather than a transcript. The companion rule is that the upstream baseline for each package must be recovered BEFORE the sweep: a package whose upstream copy was DROPPED (rather than never existing) still has a recoverable source at the drop commit's parent, and misfiling it as local-only skips the comparison and loses every fix upstream made before the drop. **A PLAN ON DISK IS NOT A PLAN APPLIED.** Persisting the manifest satisfies the resumability rule and nothing else: the deliverable is the MUTATION, so once the manifest names the exact old and new text per file, the next action is a WRITE — backup, guarded edit, ledger entry, loader verify — not another evidence probe. **The manifest's unit is the LITERAL string pair, not the finding.** A manifest recording a field's current value, a description's character count, a list of marketing phrases, or a diff's line count makes the sweep DECIDABLE but leaves every edit to be re-derived — and re-derivation is exactly the read-only work that exhausts the budget. A manifest that can answer "what changes here?" but not "what is the exact old text and the exact new text for this file?" is research, not a manifest. **The estate-wide pass may produce the candidate edit set; the PER-PACKAGE literal extraction is the expensive step and belongs to the FIRST package only.** Extract that package's literal old→new text and frontmatter field table, write it, then extract the next package's — extracting literals for every package up front is the estate-wide evidence sweep the interleave rule forbids, wearing the manifest's clothes. A new question that arrives mid-sweep is answered when its package is reached, or not at all; re-opening the evidence phase because one package raised a doubt is how a session ends with a perfect manifest and zero packages edited.

## Archive Integrity

A live skill that tells a session to load a skill this profile cannot load is a
broken instruction — the archived copy is dormant, so no session can reach it.
The executable probe finds those pointers and fails closed on its own matcher:

```
scripts/probe-archived-skill-references.py --self-test
scripts/probe-archived-skill-references.py            # every profile
scripts/probe-archived-skill-references.py --scope absent-from-live
```

Method reference: `references/archive-integrity-audit.md` — the archive
asymmetry, the hash baseline, the pointer-repair decision table, and the
profile-adaptive rules (this profile's `.archive/` root, its duplicate live
names, and its own local ownership map).

## Verification Checklist

- [ ] Tier decided deliberately (bundled bar: 5+ sessions/month; else `optional-skills/`)
- [ ] File at `skills/<category>/<name>/SKILL.md` or `optional-skills/<category>/<name>/SKILL.md`
- [ ] Frontmatter starts at byte 0 with `---`, closes with `\n---\n`
- [ ] `name`, `description`, `version`, `author`, `license`, `platforms`, `metadata.hermes.{tags, related_skills}` all present
- [ ] Description ≤ 60 chars, one sentence, ends with a period, no marketing words
- [ ] `author` credits the human contributor first
- [ ] `platforms:` audited against actual prose/scripts, not copied from a sibling
- [ ] Every `related_skills` entry resolves in-repo AND to a skill LIVE in every profile this skill ships to — where no such name exists, the list is empty and the reason is recorded so the next editor does not "repair" it back to a dead name
- [ ] Every sibling pointer in this skill's OWN prose resolves against this package's own file set — no instruction points at a sibling's `scripts/` or `references/` unless this package ships that file or the instruction is explicitly conditional
- [ ] Every skill NAME in a pointer section (`## Complementary Skills`, `## See Also`, `## Related Skills`) is the LIVE name of a skill that resolves in the shipped tree — an upstream-renamed or upstream-dead entry REPOINTED, not deleted, and the sweep scoped to pointer sections so method names are not false positives
- [ ] Every pointer-section entry CLASSIFIED before any repair — a category directory name repointed to the live skill inside it, a local reference file resolved against the package's own file set, and schema fields / product-and-tool names / historical mentions / self-references / install targets dismissed as non-pointers, so only a name that exists as a skill somewhere and is unloadable here counts as a dead pointer
- [ ] The loader half of the battery run by `scripts/check-skill-loader-readiness.py` with caps DERIVED from the loader's source, not a hand-typed threshold — invoked as `--profile <name> --skill <path-relative-to-the-skills-root>` over only the packages that profile holds, since a package the profile lacks aborts the run with no verdict, and any over-cap supporting file reported as inherited state rather than chunked away
- [ ] A NEGATIVE CONTROL proves the repaired checker still DETECTS — a known-dead entry planted on a COPY of the tree is reported and names both the package and the entry, every scope case still gives its expected verdict (including the cases that must NOT be reported), and the live trees' digests are unchanged. A clean census alone cannot certify a repair to a checker whose semantics you changed, because a blind checker prints the same zero
- [ ] No other `SKILL.md` in the tree carries the same `name:` — `skill_view("<name>")` resolves without an ambiguity error
- [ ] No legacy flat `<name>.md` sits beside a skill of that name — the loader's third lookup strategy would refuse the name
- [ ] Body follows the modern section order; commands framed through Hermes tools
- [ ] `len(SKILL.md)` measured against the 100,000-char write cap; every `references/` pointer resolves in the skill's OWN `references/` directory, and the loader-backed audit CHECKED a non-zero number of files rather than reporting 0 checked / 0 missing
- [ ] A chunked reference set reconstructs its source byte-for-byte — CONTENT compared, not length; headers excluded from the comparison; every chunk under BOTH caps; `skill_view(name, file_path="references/<chunk>.md")` resolves
- [ ] A label-repair pass audited by SPAN OVERLAP, not per-file headings — every listed page's span overlaps its chunk's range, boundary-spanning pages listed in both adjacent chunks, and every label either resolved from a canonical source or carried as a reviewed manual override
- [ ] A stale-title map asserted as a BIJECTION onto distinct current URLs — every packaged page maps to exactly one current page, every target exists in the upstream catalogue, and no page was left unresolved
- [ ] A label fix touched ONLY labels — provenance headers, the chunk manifest's table and bullets, and the filenames their first-page slug implies; chunk bodies and the source index left byte-identical — UNLESS the body carries the package's own index surface (`## Heading` + `**URL:**` marker pairs), where both halves of the pair change and the reconstruction target becomes the TRANSFORMED source
- [ ] Every anchor regeneration derived from a slug rule PROVEN against every shipped marker (not an assumed rule), with no new anchor colliding with an existing heading slug or another new anchor
- [ ] Every stale-title occurrence classified before replacement — marked heading, marker line, `**Contents:**` TOC bullet, other heading level, prose — with only the index pair rewritten
- [ ] Every relative `](#slug)` link re-checked against headings sharing that slug, and each one either re-pointed or deliberately left
- [ ] A post-write reconstruction failure triaged WRITE-vs-COMPARATOR by running the same comparator against the pristine baseline, before any rollback
- [ ] Every chunk FILENAME re-derived from the NEW first-page title, with the slug rule proven against the shipped set first — and the collision check pairwise across DISTINCT chunks, since a title can change without changing its slug and a chunk legitimately keeps its name
- [ ] A rename pass renames a chunk ONLY when its OWN first-page title changed — the duplicate-slug suffix (`-2`) is part of the name, and re-deriving without it drops a suffix the sibling chunk still needs
- [ ] Titles substituted as WHOLE elements, never substrings — one title can contain another (`Docker` inside `How to Fine-tune LLMs with Unsloth & Docker`) — and the split proven unambiguous by rebuilding the header
- [ ] Title changes asserted as an exact SET TRANSITION (`new == (old - replaced) | replacements`), scoped to the titles the map covers — a canonical map derived from one document set does not cover a sibling set's extra titles, and a subset check passes even when a required replacement never landed
- [ ] Body comparisons keyed by CHUNK NUMBER, not filename — a rename pass changes filenames, so a filename-keyed comparison reports renamed chunks as missing and new names as unexpected
- [ ] Every file-comparison sweep asserts a non-zero iteration COUNT, and every checker verdict reports a non-zero CHECKED count — an empty glob or an out-of-profile `--file` yields a PASS that tested nothing
- [ ] A fragment-level label repair scoped to the fragments that SURFACE in chunk headers — body-only fragments left verbatim, each replacement derived from its own body (not the owner page's H1), and the label map authored and persisted BEFORE the evidence sweep
- [ ] A header rewrite preserving the chunk's body SEPARATOR byte-for-byte — the blank line after the provenance header is part of the body, so the body (not the whole file) is what the backup comparison asserts
- [ ] A failed mutation rolled back to the pre-mutation BACKUP and re-applied from the clean state, never patched forward
- [ ] A manifest's filenames and character counts recomputed from the POST-WRITE files on disk — not from the pre-write objects, or the manifest contradicts the tree
- [ ] Every page-index entry classified by POSITION — link LABEL vs DESCRIPTION vs the file's own structural headings — with title checks and replacements scoped to the label slot only, so upstream-supplied prose in a description is left byte-identical
- [ ] Every curated description in a page index validated against its page's first PROSE line (skipping preamble blockquotes, code blocks and table rows), with the package's own curated set used as the outlier oracle — and no heading syntax or fragment label left in a description slot
- [ ] A curated page index NOT expanded to match upstream's page count — the subset reported as intentional, and only the entries that exist repaired
- [ ] A cross-profile digest scoped to the PACKAGE under edit, with whole-tree findings (a skill in only one profile, an inherited over-cap reference) classified as in-scope or not before acting
- [ ] An already-in-sync package adjudicated WITHOUT a mutation reports "no change needed" with its proof, rather than manufacturing a change to look productive
- [ ] Every candidate line in an adjudicated file classified PER LINE (upstream regression / upstream reword / local enhancement) — a file-level verdict is the wrong granularity, because one file routinely holds two of the three
- [ ] An installed package reconciled against upstream dated by BODY EQUALITY against older upstream revisions — equal ⇒ stale upstream revision (REPLACE), unequal ⇒ genuine local edit (MERGE, never overwrite), and the verdict taken PER FILE
- [ ] A package with no upstream copy at HEAD classified as DROPPED-vs-never-existed, with the drop commit's PARENT read as the recoverable upstream baseline — never filed as local-only
- [ ] The installed skill's IDENTITY (`name:` and directory) preserved when upstream renamed the skill — upstream's body is adopted under the installed name
- [ ] Every `related_skills` entry in an ADOPTED upstream frontmatter re-filtered against the shipped tree and every target profile, with the removed entries recorded
- [ ] Every file and script path named by an ADOPTED upstream BODY resolved against the package being shipped — upstream's own dangling pointers are defects to drop, not a baseline to inherit
- [ ] An adopted upstream frontmatter re-DERIVED per FIELD rather than copied whole — `description`, `related_skills` and `platforms` each judged independently, because a package can match upstream byte-for-byte and still predate the house standard
- [ ] Upstream baselines and per-file diffs resolved in ONE bounded pass written to disk (`scripts/diff-installed-vs-upstream.py --skill NAME [--drop-rev COMMIT] --out FILE`), so the estate's upstream evidence is one artifact rather than one probe per package
- [ ] Once the manifest names the exact old and new text per file, the next action is a WRITE — backup, guarded edit, ledger entry, loader verify — not another evidence probe
- [ ] The manifest's unit is the LITERAL string pair — a manifest holding a field's current value, a description's character count, a marketing-phrase list, or a diff's line count is DECIDABLE but leaves every edit to be re-derived, and re-derivation is the read-only work that exhausts the budget
- [ ] The estate-wide pass produces the candidate edit set only; the per-package LITERAL extraction (exact old→new text, both frontmatters side by side) runs for the FIRST package, is written, and only then starts the next package
- [ ] One ledger entry written per MUTATED profile, each carrying the full before/after manifests rather than a pre-computed diff — its paths asserted to be a SET and every hash asserted to differ, because the ledger DROPS an unchanged path from the record instead of flagging it
- [ ] Every ledger entry's `before` hash is the bytes ACTUALLY on disk immediately before THAT mutation — taken from the previous entry's `after` manifest for paths the ledger has already seen, and cross-checked against the backup, because a backup taken before an earlier repair records a hash for a state that never existed in that profile's history
- [ ] Every ledger entry's RETURNED ID asserted non-null and the profile's ledger file asserted to have grown — a swallowed append records nothing while the script still reports success
- [ ] The applied bytes compared against the PLAN's own computed bytes in every profile, and the backup asserted to still hold the pre-edit bytes for each touched file
- [ ] A trimmed SKILL.md verified in the profile that OWNS it — `skill_view` for the active profile, a loader read with that profile's `HERMES_HOME` for a sibling profile
- [ ] No machine-local paths anywhere in the file
- [ ] Each ordered step has a checkable completion criterion
- [ ] Tests at `tests/skills/test_<skill>_skill.py` pass under `scripts/run_tests.sh` (OPTIONAL: that runner ships with the repository, not with the skill)
- [ ] Docs regenerated with scope discipline; the navigation data has exactly one entry for the slug
- [ ] `git add` + commit on the intended branch; PR opened
- [ ] A change destined for the UPSTREAM repo re-resolved against the repo's own inventory before staging - the repo tree is one root and a fourth universe beside the profiles, a profile-scoped repair is not automatically a repo defect, and upstream's live value is preserved where the repo resolves it
- [ ] Every changed `related_skills` entry checked against BOTH resolution keys the repo uses (shipped directory name and frontmatter `name:`), and every name found in a fenced YAML EXAMPLE classified as an example rather than repaired
- [ ] The port committed from a BRANCH based on `origin/main` - not from a detached HEAD and not from a base many commits behind - with unrelated lockfile/workspace churn excluded by staging by path, and push permission and fork state checked before a PR is promised
- [ ] The repo's own gates run on the ported package and BASELINED on the unmodified tree first, so upstream's own advisory warnings are not attributed to the change; a reference file naming a skill the tree does not ship is treated as a hard fail
- [ ] Each of the repo's THREE gate layers run and pass - the pre-commit lint jobs, the pre-push code-health ratchet (per-function complexity within target, no blind `except Exception`, a `timeout=` on every subprocess), and the repo's own test suite - with a clean pre-commit NOT treated as evidence the branch is pushable, and any mechanical lint-driven rewrite proven behaviour-preserving by running the pre- and post-rewrite copies over the same inputs and comparing stdout, stderr and exit status byte for byte
