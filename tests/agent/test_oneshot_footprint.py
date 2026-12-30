"""One-shot sessions (``hermes chat -q``) trim the self-improvement prompt footprint.

Across 21 one-shot benchmark trajectories the agent created 7 skills and patched a bundled one
mid-task, spent 37 of ~215 tool calls on skill_view/skill_manage, and spawned review subagents of
its own work. None of that has a consumer in a finite run. The marker is the same
``HERMES_SINGLE_QUERY_SESSION`` the approval gate and delegation dispatcher read, so an interactive
session — the control in every test here — keeps the full surface.
"""

import pytest

from agent import oneshot_footprint
from agent.prompt_builder import build_skills_system_prompt


@pytest.fixture
def oneshot(monkeypatch):
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")


def _tools(*names):
    return [{"type": "function", "function": {"name": n}} for n in names]


def test_oneshot_skills_prompt_drops_authoring_coaching(oneshot, interactive_prompt, tmp_path):
    """-q: a skills prompt that neither asks to save/patch skills nor pushes process skills; skill reading
    stays. The interactive prompt for the same skills dir is the control."""
    prompt = build_skills_system_prompt(available_tools={"skill_view", "skills_list"}, skills_dir_override=_skills_dir(tmp_path))
    assert "demo-skill" in prompt and "skill_view" in prompt
    assert "skill_manage" not in prompt and "offer to save as a skill" not in prompt
    assert "skill_manage" in interactive_prompt and "offer to save as a skill" in interactive_prompt


def _skills_dir(tmp_path):
    d = tmp_path / "skills" / "misc" / "demo-skill"
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text("---\nname: demo-skill\ndescription: Demo skill for tests.\n---\n# Demo\n", encoding="utf-8")
    return tmp_path / "skills"


@pytest.fixture
def interactive_prompt(tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)
    prompt = build_skills_system_prompt(available_tools={"skill_view", "skills_list", "skill_manage"},
                                        skills_dir_override=_skills_dir(tmp_path))
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    return prompt


def test_oneshot_with_terminal_names_existing_skills_search(oneshot, tmp_path):
    """A one-shot session that has a terminal may be told the existing CLI command.

    The sentence uses the agent's own task words. skill_view stays, skill authoring stays gone,
    and no new model tool is introduced.
    """
    prompt = build_skills_system_prompt(
        available_tools={"skill_view", "skills_list", "terminal"},
        skills_dir_override=_skills_dir(tmp_path),
    )
    assert "hermes skills search" in prompt
    assert "your own task words" in prompt
    assert "skill_view(name)" in prompt
    assert "do not create or edit" in prompt
    assert "security scan and approval" in prompt
    assert "skill_manage" not in prompt and "offer to save as a skill" not in prompt
    assert "skills_search(" not in prompt


def test_oneshot_local_only_omits_terminal_skills_search(oneshot, tmp_path):
    """Local skill readers without a terminal stay on skill_view. No hub command is named."""
    prompt = build_skills_system_prompt(
        available_tools={"skill_view", "skills_list"},
        skills_dir_override=_skills_dir(tmp_path),
    )
    assert "skills search" not in prompt
    assert "skill_view(name)" in prompt
    assert "do not create or edit" in prompt


def test_missing_terminal_omits_skills_search(oneshot, tmp_path, monkeypatch):
    """Unknown tools and an interactive session without terminal both omit the command."""
    unknown = build_skills_system_prompt(
        available_tools=None, skills_dir_override=_skills_dir(tmp_path))
    assert "skills search" not in unknown

    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)
    interactive = build_skills_system_prompt(
        available_tools={"skill_view", "skills_list", "skill_manage"},
        skills_dir_override=_skills_dir(tmp_path),
    )
    assert "skills search" not in interactive
    assert "skill_manage" in interactive and "offer to save as a skill" in interactive


def test_interactive_terminal_keeps_authoring_and_names_search(tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)
    prompt = build_skills_system_prompt(
        available_tools={"skill_view", "skills_list", "skill_manage", "terminal"},
        skills_dir_override=_skills_dir(tmp_path),
    )
    assert "hermes skills search" in prompt
    assert "your own task words" in prompt
    assert "security scan and approval" in prompt
    assert "skill_manage" in prompt and "offer to save as a skill" in prompt


def test_search_guidance_does_not_add_a_model_tool(oneshot):
    kept = {t["function"]["name"] for t in oneshot_footprint.prune_oneshot_tools(
        _tools("skill_manage", "skill_view", "skills_list", "terminal"))}
    assert kept == {"skill_view", "skills_list", "terminal"}


def test_oneshot_delegation_budget_charges_total_children_then_refuses(oneshot, monkeypatch):
    from agent.subagents import spawn as delegate_tool

    monkeypatch.setattr(delegate_tool, "_get_oneshot_max_children", lambda: 2)
    parent = type("P", (), {})()
    oversized = delegate_tool._oneshot_spawn_budget(parent, 3)
    assert oversized and "3 runnable" in oversized and "2 remaining" in oversized
    assert "exhausted" not in oversized
    assert not getattr(parent, "_oneshot_children_spawned", 0)
    assert delegate_tool._oneshot_spawn_budget(parent, 1) is None
    oversized = delegate_tool._oneshot_spawn_budget(parent, 2)
    assert oversized and "1 remaining" in oversized
    assert delegate_tool._oneshot_spawn_budget(parent, 1) is None
    err = delegate_tool._oneshot_spawn_budget(parent, 1)
    assert err and "exhausted" in err and "2/2 subagents used" in err and "oneshot_max_children" in err
    # Interactive sessions are never charged, whatever the count.
    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION")
    assert delegate_tool._oneshot_spawn_budget(parent, 50) is None


def test_gateway_owned_oneshot_session_keeps_skill_manage_and_takes_its_prompt_from_the_frozen_policy(tmp_path, monkeypatch):
    """The gateway daemon never has the client's HERMES_SINGLE_QUERY_SESSION: a `chat -q` session it owns is
    one-shot by its frozen ``oneshot`` source, so it gets the one-shot skills prompt; its tool list still offers
    skill_manage (one-shots may author skills). An interactive session's policy wins over a stray daemon env
    marker, keeping its system prompt (the prompt-cache prefix) unchanged."""
    from gateway.session_local_inventory import _policy_tools
    from gateway.session_policy import build_policy, policy_scope

    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)
    skills = _skills_dir(tmp_path)

    def shape(source):
        policy = build_policy({"source": source, "cwd": str(tmp_path), "model": "m"}, {})
        with policy_scope(policy):
            names = {t["function"]["name"] for t in _policy_tools(policy, {})[1]}
            prompt = build_skills_system_prompt(available_tools={"skill_view", "skills_list", "skill_manage"},
                                                skills_dir_override=skills)
        return names, prompt

    names, prompt = shape("oneshot")
    assert "skill_manage" in names
    assert prompt.startswith(oneshot_footprint.ONESHOT_SKILLS_LOAD_GUIDANCE) and "offer to save as a skill" not in prompt

    interactive = build_skills_system_prompt(available_tools={"skill_view", "skills_list", "skill_manage"},
                                             skills_dir_override=skills)
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")  # inherited by a daemon a -q client auto-started
    assert shape("cli")[1] == interactive
