---
name: hermes-agent-skill-authoring
description: "Author in-repo SKILL.md files: frontmatter and structure."
version: 2.1.0
author: Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [skills, authoring, hermes-agent, conventions, skill-md]
    related_skills: [requesting-code-review]
---

# Authoring Hermes-Agent Skills (in-repo)

## When to Use

Use for creating/editing `SKILL.md` under repo `skills/` or `optional-skills/`. In-repo skills are created with `write_file` + `git add` (user-local skills use `skill_manage`). Prefer `optional-skills/` for niche/heavy skills; do not write router/index skills.

## Procedure

Authoritative rules are executable — run them instead of relying on prose:

1. Read an existing peer `SKILL.md` in the target category for structure.
2. Write `SKILL.md` (and offline tests at `tests/skills/test_<name>_skill.py` where logic is added).
3. Run `python apps/docs/scripts/generate-skill-docs.py` and keep only your skill's generated page, catalog row and `apps/docs/src/lib/navigation-data.ts` entry.
4. Verify with `scripts/run_tests.sh tests/skills/test_authoring_standards.py -q` and `python scripts/check`. Frontmatter and style errors from `tests/skills/test_authoring_standards.py`, `_validate_frontmatter` and `tools/skill_linter.py` are the source of truth.

## Verification

`scripts/run_tests.sh tests/skills/test_authoring_standards.py -q` passes and `python scripts/check` reports no new skill findings.
