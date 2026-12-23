"""Tests for ``skills.loading: lazy`` — the pointer-line skills index (issue #2045).

Lazy mode replaces the per-skill ``<available_skills>`` rows with ONE pointer line
(count + category names + activation protocol). Discovery stays live via ``skills_list``
(a disk scan) and, when a capability-catalog plugin provides them, ``capability_search`` /
``capability_detail``. Eager mode (the default) must remain byte-identical.
"""

import pytest

from agent.prompt_builder import build_skills_system_prompt
from agent.skill_utils import get_skills_loading_mode


def _seed_skill(hermes_home, name, description, category="demo"):
    skill_dir = hermes_home / "skills" / category / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n# {name}\nbody\n",
        encoding="utf-8",
    )


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.chdir(tmp_path)
    return hermes_home


def _write_config(hermes_home, body):
    (hermes_home / "config.yaml").write_text(body, encoding="utf-8")


class TestSkillsLoadingModeReader:
    def test_defaults_to_eager(self, isolated_home):
        assert get_skills_loading_mode() == "eager"

    def test_invalid_value_falls_back_to_eager(self, isolated_home):
        _write_config(isolated_home, "skills:\n  loading: bogus\n")
        assert get_skills_loading_mode() == "eager"

    def test_accepts_lazy_case_insensitively(self, isolated_home):
        _write_config(isolated_home, "skills:\n  loading: LAZY\n")
        assert get_skills_loading_mode() == "lazy"


class TestLazyPointerRendering:
    def test_renders_pointer_not_rows(self, isolated_home):
        _seed_skill(isolated_home, "alpha-skill", "alpha description")
        _seed_skill(isolated_home, "beta-skill", "beta description", category="other")
        _write_config(isolated_home, "skills:\n  loading: lazy\n")
        result = build_skills_system_prompt()
        assert "lazy" in result.lower()
        assert "2 skills" in result
        assert "demo" in result and "other" in result
        assert "skills_list" in result and "skill_view" in result
        # No per-skill description rows are injected.
        assert "alpha description" not in result
        assert "- alpha-skill:" not in result

    def test_eager_default_unchanged(self, isolated_home):
        _seed_skill(isolated_home, "alpha-skill", "alpha description")
        result = build_skills_system_prompt()
        assert "- alpha-skill: alpha description" in result
        assert "lazy" not in result.lower()

    def test_respects_disabled_skills(self, isolated_home):
        """The pointer count reflects the same visibility gates as the eager index."""
        _seed_skill(isolated_home, "alpha-skill", "alpha description")
        _seed_skill(isolated_home, "old-tool", "deprecated tool")
        _write_config(isolated_home, "skills:\n  loading: lazy\n  disabled: [old-tool]\n")
        result = build_skills_system_prompt()
        assert "1 skill" in result
        assert "old-tool" not in result

    def test_cache_key_includes_loading_mode(self, isolated_home):
        """Flipping skills.loading invalidates the served index (no stale eager bytes)."""
        _seed_skill(isolated_home, "alpha-skill", "alpha description")
        eager = build_skills_system_prompt()
        assert "- alpha-skill:" in eager
        _write_config(isolated_home, "skills:\n  loading: lazy\n")
        lazy = build_skills_system_prompt()
        assert "- alpha-skill:" not in lazy
        again = build_skills_system_prompt()
        assert again == lazy  # stable within a mode

    def test_capability_tools_named_only_when_present(self, isolated_home):
        """No dangling references: capability_search is named only when the session has it."""
        _seed_skill(isolated_home, "alpha-skill", "alpha description")
        _write_config(isolated_home, "skills:\n  loading: lazy\n")
        without = build_skills_system_prompt(
            available_tools={"skills_list", "skill_view", "skill_manage"})
        with_tools = build_skills_system_prompt(
            available_tools={"skills_list", "skill_view", "skill_manage",
                             "capability_search", "capability_detail"})
        assert "capability_search" not in without
        assert "capability_search" in with_tools

    def test_empty_catalog_renders_nothing(self, isolated_home):
        _write_config(isolated_home, "skills:\n  loading: lazy\n")
        assert build_skills_system_prompt() == ""

    def test_singular_grammar(self, isolated_home):
        _seed_skill(isolated_home, "only-skill", "the only one")
        _write_config(isolated_home, "skills:\n  loading: lazy\n")
        result = build_skills_system_prompt()
        assert "1 skill " in result
        assert "1 skills" not in result
