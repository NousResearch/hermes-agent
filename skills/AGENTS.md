# skills/ + optional-skills/ — bundled skills, authoring standards, curator

Applies on top of the root `AGENTS.md`. Long-form: `apps/docs/content/en/developer-guide/creating-skills.md`;
user docs: `apps/docs/content/en/user-guide/features/skills.md`, `curator.md`.

## Two surfaces

- **`skills/`** — built-in, loadable by default, organised by category (`skills/software-development/`, `skills/media/`).
- **`optional-skills/`** — heavier/niche skills shipped but NOT active; installed via
  `hermes skills install official/<category>/<skill>` (adapter `tools/skills_hub_official.py`
  `OptionalSkillSource`). Reuse a category folder that already exists in either tree.

Reviewing a skill PR: check the target directory — heavy-dep or niche skills go to `optional-skills/`.

## SKILL.md frontmatter

`name`, `description`, `version`, `author`, `license`, `platforms` (OS gate: `[macos]`,
`[linux, macos]`, ...), `metadata.hermes.tags`,
`metadata.hermes.related_skills` (each must name a shipped skill), `metadata.hermes.config` (config.yaml settings the skill needs —
stored under `skills.config.<key>`, prompted during setup, injected at load). Top-level `tags:` /
`related_skills:` are read when the `metadata.hermes` ones are absent. `name` equals the directory name;
the category is the parent directory, not a field.

## Authoring standards (HARDLINE — `tests/skills/test_authoring_standards.py` checks the mechanical part)

Every new or modernised skill — bundled, optional, or contributed — meets all of these before merge:

1. **`description` ≤ 60 chars, one sentence, ends with a period.** Long descriptions bloat listings
   and dilute attention when many skills load. State the capability, not the implementation; no
   marketing words ("powerful", "comprehensive", "seamless", "advanced"); don't repeat the name or
   the category name (the skill index already prints the category above the skill). 60 is the width
   the index shows by default (`SKILL_PROMPT_DESC_LIMIT`); a user's `skills.index_desc_limit` widens
   their own index and `skill_manage` budget, never this standard.
2. **Prose references native Hermes tools or the MCP servers the skill expects, in backticks**
   (`terminal`, `web_extract`, `read_file`, `patch`, `search_files`, `vision_analyze`,
   `browser_exec`, `delegate_task`). Never name shell utilities the agent has wrapped: `grep` →
   `search_files`, `cat`/`head`/`tail` → `read_file`, `sed`/`awk` → `patch`, `find`/`ls` →
   `search_files target='files'`. MCP dependencies are named with setup in `## Prerequisites`.
   Third-party CLIs and pipelines are fine inside script files, not as the headline surface.
<!-- no-tmp: ok — names the POSIX-only anti-pattern reviewers look for -->
3. **`platforms:` gating is audited against actual script imports.** POSIX-only primitives (hardcoded `/tmp`,
   `fcntl`, `termios`, `os.setsid`, `os.kill(pid, 0)`, `/proc`, `signal.SIGKILL`,
   bash heredocs, `osascript`, `apt`, `systemctl`) require a platform declaration. Fix cross-platform
   first (`tempfile.gettempdir`, `pathlib.Path`, `psutil.pid_exists`, Python filtering instead of
   `grep`); gate narrower only when the dependency is genuinely platform-bound.
4. **`author` credits the human first.** External contributor's real name + GitHub handle first,
   "Hermes Agent" second. A commit authored as "Hermes Agent" (they drafted with Hermes) is replaced
   with the human's name — credit the human, not the tool.
5. **Modern section order:** `# <Skill> Skill`, 2–3 sentence intro (what it does and doesn't),
   `## When to Use`, `## Prerequisites`, `## How to Run`, `## Quick Reference`, `## Procedure`,
   `## Pitfalls`, `## Verification`. ~200 lines for a complex skill, ~100 simple. Cut intro fluff,
   marketing prose, and env-var re-explanations already in Prerequisites.
6. **`scripts/`, `references/`, `templates/`.** Don't make the model inline-write parsers or
   non-trivial logic every call — ship a helper script and reference it by skill-relative path.
7. **Tests at `tests/skills/test_<skill>_skill.py`**, stdlib + pytest + `unittest.mock` only, no
   live network. Run `scripts/run_tests.sh tests/skills/test_<skill>_skill.py -q`.
8. **`.env.example` additions sit in a clearly delimited block.** Contributor copies of the file are
   usually stale; edits outside the skill's own block are dropped during salvage.
9. **Mandatory rules are gates, not mechanism descriptions.** A rule that explains how to do X
   without stating when X must happen reads as optional advice and gets skipped. A hard rule carries
   a trigger tied to a workflow moment ("before reporting done", "when planning the delegation"),
   unambiguous modality ("every…", "never…" — not "route X through Y"), and a definition of done it
   blocks on. Cross-skill references carry their timing, not a bare "see <skill>". Self-test: would
   the sentence look wrong to someone who just decided to skip it?

No `offset`/`limit` pagination on skill-loading tools — the agent must read a skill fully (root).
After changing a SKILL.md, run `just docs-generate` and commit the regenerated pages (CI compares them).
No machine-local paths (`/home/<you>/`), and at most 100k characters per SKILL.md.

## Curator (skill lifecycle)

Background maintenance that tracks usage on agent-created skills and auto-archives stale ones;
archives go to `~/.hermes/skills/.archive/` and are restorable. Core `agent/curator.py` (review
loop, auto-transitions, LLM review prompt) + `agent/curator_backup.py` (tar.gz snapshot before an LLM
consolidation pass); CLI `hermes curator` (`hermes_cli/curator.py::_SUBCOMMANDS`); telemetry
`tools/skill_usage.py` owns `~/.hermes/skills/.usage.json` (use counts, `state` active/stale/archived,
`pinned`). Config: `curator:` in `hermes_cli/config_defaults.py`. The LLM pass is off by default
(`curator.consolidate`) and routes through `auxiliary` (`agent/AGENTS.md`).

Invariants: touches only `created_by: "agent"` skills (bundled + hub-installed are off-limits;
`prune_builtins` lets the deterministic inactivity walk archive bundled skills but never adds them
to the LLM pass's candidate list, and neither are `skills.disabled` names, which `skill_view`
refuses — the fork must only be offered skills it can read and write);
never deletes — archive is the maximum (only a user's `hermes curator purge` deletes); pinned skills are exempt from every auto-transition and
the LLM review; `skill_manage(action="delete")` refuses pinned skills while patch/edit/write_file/
remove_file still work so the agent can keep improving them; a user-locked skill
(`hermes curator lock`) refuses every agent write.
