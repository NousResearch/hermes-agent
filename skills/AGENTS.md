# skills/ + optional-skills/

Applies on top of root `AGENTS.md`.

- `skills/` is bundled/default-on; `optional-skills/` is opt-in via `hermes skills install official/<category>/<skill>`. Heavy/niche skills go to `optional-skills/`.
- Authoring rules are enforced by `tests/skills/test_authoring_standards.py`, `tools/skill_manager_tool.py::_validate_frontmatter` and `tools/skill_linter.py` — fix their reported errors; prose limits are not maintained here.
- Curator invariants (implementation: `agent/curator.py`, CLI `hermes curator`): only touch `created_by: "agent"` skills (except explicit `prune_builtins` inactivity archive); archive, never delete; pinned skills and `skills.disabled` names are exempt from auto-transitions and pinned skills from `skill_manage` delete.
