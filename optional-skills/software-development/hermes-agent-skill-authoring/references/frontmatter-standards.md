# Frontmatter and pointer standards (in-repo skills)

Depth for the always-on rules in SKILL.md's "Required Frontmatter" section.

## What the validator actually enforces

Source of truth: `tools/skill_manager_tool.py::_validate_frontmatter`.

| Requirement | Failure looks like |
|---|---|
| `---` as the FIRST bytes (no leading blank line, no BOM) | "Invalid frontmatter" / parse error |
| Closing `\n---\n` before the body | body swallowed into the frontmatter |
| Parses as a YAML mapping | a list or scalar → rejected |
| `name` present | missing key |
| `description` present | missing key (validator ceiling 1024 chars — NOT the standard) |
| Non-empty body after the closing `---` | rejected |

The validator does NOT check `platforms:`, `author` format, tests, or docs — review does. Passing the validator is necessary and nowhere near sufficient.

## `description` (HARDLINE — the validator's 1024 is not the standard)

- **≤ 60 characters.** One sentence. Ends with a period.
- State the capability, not the implementation.
- Don't repeat the skill name or its category name — the index prints the category above the skill.
- No marketing words ("powerful", "comprehensive", "seamless", "advanced").
- 60 is the width the system-prompt skill index shows; `skill_manage` rejects a new or changed description over it, and the index clips a longer legacy one at a word boundary.
- **A `:` needs double quotes.** Unquoted, YAML parses it as a mapping and the docs generator crashes. Quotes don't count toward the 60.

Good: `Track named companies for material news with cited digests.`

Bad: `Use when a user asks to monitor named competitors or companies for product launches, pricing changes, funding, ...` (240 chars — rejected in review)

## `author`

- Credit the **human first**, then "Hermes Agent" as secondary collaborator: `Ben Barclay (benbarclue), Hermes Agent`.
- Never `author: Hermes Agent` alone for contributed skills — credit the human, not the tool, even (especially) when an agent drafted the text.
- Maintainer-authored skills: `Teknium (teknium1), Hermes Agent`.

## `related_skills`

- Every entry must resolve to an existing **in-repo** skill in the same tree state as your PR. Do not reference skills that were only planned, live in another PR, or exist only in `~/.hermes/skills/`.
- Verify each entry: `search_files(pattern='<name>', target='files', path='skills')` (and `optional-skills/`).
- An entry names a LOADABLE skill, so it must resolve to a `SKILL.md`. A `name:` in an ordinary `references/*.md` is not a skill and will not resolve — the loader indexes `SKILL.md` files only.
- **The runtime reads BOTH forms** — inline `related_skills: [a, b]` and the YAML block list — so an unresolvable name is a dead entry whichever form you wrote it in. Pick the form your tree's checkers can read: a block list hides its entries from any checker that parses only the inline form, so verify block-list entries structurally.
- **The house form is the NESTED one, and you can settle it by measurement rather than by guessing.** Count the live skills in the estate that carry the field at all, and split them by form: a large majority nested under `metadata.hermes.related_skills`, and essentially none inline-only or mixed. That makes the choice mechanical — write the nested form, because a checker written against the house form must parse the house form, and a package carrying a MIXED form is the thing that breaks such a checker. Write a new entry in the nested form even when the package you are editing happens to use the other one, and say so in the report, so the next editor converges instead of alternating.
- **Measure the house form PER FIELD — a field's nesting does not transfer to its siblings.** The nesting evidence for `related_skills` says nothing about `tags`: the same upstream tree carries `metadata.hermes.tags` in most packages and a flat top-level `tags:` in others, because the two fields were written by different passes. Copying a package's shape for `related_skills` while keeping its flat `tags:` (or the reverse) is correct, and "normalising" a flat `tags:` to nested — or re-flattening a nested one — on the strength of a sibling field's measurement is an unrequested edit that changes bytes no rule asked you to change.

## Upstream frontmatter is SOURCE MATERIAL, not a standard to adopt

An upstream package's frontmatter can PREDATE the house standard, so adopting it wholesale imports the defect the adoption was meant to fix — and a package that is byte-identical to upstream can still need frontmatter edits, because upstream itself is out of date.

- **Adopt upstream's BODY and RE-DERIVE its frontmatter.** Take the body prose as upstream's content; rebuild each frontmatter field against the house rules rather than copying the field.
- **Judge each field INDEPENDENTLY.** A package can carry an upstream field that is already correct and another that is stale, in the same frontmatter. `description` length, `related_skills` nesting and resolvability, and the `platforms` declaration each get their own verdict — a single file-level verdict ("upstream is newer", "upstream is out of date") is the wrong granularity and silently keeps or silently drops one of them.
- **An upstream `related_skills` list is filtered, not inherited.** Every entry must still resolve in the tree you ship into AND in every target profile; an entry upstream has since dropped is dead in your tree even though the name still resolves everywhere. Record the entries you removed, or the next editor cannot tell the removal from an oversight.
- **An upstream `platforms` list is a claim about the UPSTREAM package.** Audit the installed tree's own content and set the list from what it documents — an upstream list copied verbatim can gate the installed guidance off on the platform that guidance is for.
- **The platform EVIDENCE must not include the platform DECLARATION.** When the audit scans the installed package for platform signals, the `platforms:` frontmatter line — and the rest of the frontmatter — is a CLAIM, not content. Scanning it makes the audit circular: the field under test becomes its own evidence, and a package that declares a platform it does not document then widens its own list. Exclude the frontmatter, then scan the body and the reference files.
- **A platform named in a sentence that ROUTES the reader away from it is not evidence for it.** A WSL2 line tells a Windows user to run Linux; a Docker line tells any host to run neither natively. Read the SENTENCE, not the token — an audit that greps for the platform name alone credits the package with guidance for a platform it explicitly tells the reader to avoid.

## Cross-skill pointer hygiene

A skill that names another skill by `name:` creates a pointer the runtime resolves at load time, and a `name:` collision between two `SKILL.md` files makes BOTH unloadable.

The audit that finds dead pointers, duplicate `name:` collisions, and the checkers that prove a tree clean live in THIS package's own `references/` and `scripts/` — read `references/archive-integrity-audit.md` and `references/archive-integrity-repair-run.md`, and run `scripts/check-skill-name-collisions.py` — before shipping a skill whose frontmatter or prose names another skill, and before writing a new scanner over your own tree.

To prove a tree free of ambiguous names, run this package's `scripts/check-skill-name-collisions.py --self-test` first, then the same script against your tree — it drives the loader's own resolution, so it catches the legacy flat `<name>.md` form a `SKILL.md` census cannot see.

### The three loader lookup strategies

A `SKILL.md` census covers only one of them:

1. a directory skill (`<name>/SKILL.md`),
2. a recursive match on directory OR frontmatter `name:`,
3. a **LEGACY FLAT** `<anywhere>/<name>.md` — it carries no `SKILL.md`, so it never appears in a skill list or a `name:` census, yet it makes the name unloadable when it differs by a byte from a real skill of that name beside it.

Two candidates the loader cannot choose between make a name unloadable by bare name — it raises an "ambiguous skill name" error rather than guessing. Byte-identical copies may still resolve (one wins by path depth), which is exactly why the breakage hides: it surfaces only after a repair edits one copy and the two diverge by a byte.

**A not-found identifier is usually not a defect.** Classify it before counting it: archive-only, sibling-profile-only, or not-a-skill at all. A `DESCRIPTION.md` in every category folder collides with itself — no skill carries that name, and consolidating it would break the prompt index for no gain.
