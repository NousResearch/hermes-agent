"""The skills index tells an agent without skill_manage to report skill fixes instead of patching them.

A delegated worker keeps skills_list/skill_view but not skill_manage, so the index must not ask it to
"fix it with skill_manage(action='patch')" or to update/save skills. A session that holds skill_manage (every
parent) gets the index byte-for-byte as before; the golden parent prompts in tests/ci/test_prompt_surface.py
pin that too. The skills-prompt LRU is keyed by the tool set, so the two variants never serve each other.
"""
import pytest

PARENT_LINES = ("If a skill has issues, fix it with skill_manage(action='patch').\n"
                "After difficult/iterative tasks, offer to save as a skill. If a skill you loaded was missing steps, "
                "had wrong commands, or needed pitfalls you discovered, update it before finishing.\n")
READ_ONLY = {"skills_list", "skill_view", "read_file", "terminal"}
WITH_MANAGE = READ_ONLY | {"skill_manage"}


@pytest.fixture
def skills_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "skills" / "ops" / "deploy").mkdir(parents=True)
    (home / "skills" / "ops" / "deploy" / "SKILL.md").write_text(
        "---\nname: deploy\ndescription: Use when deploying.\n---\n\n# Deploy\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    from agent.prompt_builder import clear_skills_system_prompt_cache
    clear_skills_system_prompt_cache(clear_snapshot=True)
    yield home
    clear_skills_system_prompt_cache(clear_snapshot=True)


def _index(tools):
    from agent.prompt_builder import build_skills_system_prompt
    return build_skills_system_prompt(available_tools=tools)


def test_a_worker_without_skill_manage_is_told_to_report_not_patch(skills_home):
    text = _index(READ_ONLY)
    assert "- deploy: Use when deploying." in text and "skill_view(name)" in text
    assert "skill_manage" not in text
    assert "offer to save as a skill" not in text and "update it before finishing" not in text
    assert "final response" in text and "report" in text


@pytest.mark.parametrize("tools", [WITH_MANAGE, None], ids=["holds-skill-manage", "unknown-tools"])
def test_a_session_with_skill_manage_keeps_the_index_unchanged(skills_home, tools):
    assert PARENT_LINES in _index(tools)


def test_the_cached_variants_never_cross(skills_home):
    from agent.prompt_builder import clear_skills_system_prompt_cache

    parent_first, worker_first = _index(WITH_MANAGE), _index(READ_ONLY)
    # Served from the LRU now; interleaving must keep each variant intact and byte-stable.
    assert [_index(READ_ONLY), _index(WITH_MANAGE), _index(READ_ONLY)] == [worker_first, parent_first, worker_first]
    clear_skills_system_prompt_cache(clear_snapshot=True)
    assert _index(WITH_MANAGE) == parent_first and _index(READ_ONLY) == worker_first
    assert parent_first != worker_first


def _agent(names):
    from types import SimpleNamespace
    return SimpleNamespace(valid_tool_names=frozenset(names), platform="cli", enabled_toolsets=None,
                           disabled_toolsets=None, skip_context_files=True)


@pytest.mark.parametrize("scoped, expect_patch_line", [({"skill_manage"}, True), (set(), False)],
                         ids=["deferred-parent-or-granted", "deferred-denied"])
def test_the_index_follows_effective_skill_manage_behind_tool_call(skills_home, monkeypatch, scoped, expect_patch_line):
    """skill_manage deferred behind tool_call (in the session's scope) counts as held; out of scope it does not.
    The agent's own tool set is never mutated, and the two variants never cross in the prompt LRU."""
    import agent.tool_executor as te
    from agent.system_prompt import _skills_prompt
    names = READ_ONLY | {"tool_call", "tool_search"}
    agent = _agent(names)
    monkeypatch.setattr(te, "_tool_search_scoped_names", lambda a: set(scoped) | {"web_search"})
    text = _skills_prompt(agent)
    assert agent.valid_tool_names == frozenset(names)
    assert (PARENT_LINES in text) is expect_patch_line
    assert ("skill_manage" in text) is expect_patch_line
    other = set() if scoped else {"skill_manage"}
    monkeypatch.setattr(te, "_tool_search_scoped_names", lambda a: other | {"web_search"})
    assert (PARENT_LINES in _skills_prompt(agent)) is (not expect_patch_line)
