"""Description edits reach the model without rebuilding a session's system prompt."""
from types import SimpleNamespace

import pytest

from agent import prompt_builder
from agent.skills_index_delta import stage_skills_index_note
from agent.turn_context import consume_skills_index_note


@pytest.fixture
def write_skill(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(prompt_builder, "get_disabled_skill_names", lambda *_: set())
    prompt_builder.clear_skills_system_prompt_cache(clear_snapshot=True)

    def write(name, description, category="devops"):
        path = tmp_path / "skills" / category / name / "SKILL.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"---\nname: {name}\ndescription: '{description}'\n---\nBody.\n", encoding="utf-8")
        return path

    return write


def _agent():
    return SimpleNamespace(valid_tool_names={"skills_list", "skill_view", "skill_manage"}, platform="cli")


def _turn(agent, prompt, history):
    stage_skills_index_note(agent, prompt, history)
    note = consume_skills_index_note(agent)
    msg = {"role": "user", "content": "Next turn"}
    if note:
        msg["api_content"] = f"Next turn\n\n{note}"
    history.extend([msg, {"role": "assistant", "content": "OK"}])
    return note


def test_description_edit_is_announced_once_per_change(write_skill):
    write_skill("build-ops", "Build packages.")
    prompt = prompt_builder.build_skills_system_prompt()
    agent, history = _agent(), []
    assert _turn(agent, prompt, history) == ""

    write_skill("build-ops", "Build and publish [drafts]")
    note = _turn(agent, prompt, history)
    assert note.endswith("\nUpdated:\n    - build-ops: Build and publish [drafts]]")
    assert _turn(agent, prompt, history) == ""
    assert _turn(_agent(), prompt, history) == ""

    write_skill("build-ops", "Build and publish releases.")
    assert "\nUpdated:\n    - build-ops: Build and publish releases." in _turn(_agent(), prompt, history)
    rebuilt = prompt_builder.build_skills_system_prompt()
    assert _turn(agent, rebuilt, history) == ""
    assert _turn(_agent(), rebuilt, history) == ""

    write_skill("build-ops", "Build packages.")
    assert "accurate again" in _turn(_agent(), prompt, history)
    assert _turn(_agent(), prompt, history) == ""


def test_description_update_coexists_with_additions_and_removals(write_skill):
    write_skill("build-ops", "Build packages.")
    obsolete = write_skill("old-ops", "Run old tasks.", category="legacy")
    write_skill("test-ops", "Run tests.", category="testing")
    prompt = prompt_builder.build_skills_system_prompt()
    history = []

    published = write_skill("publish-ops", "Publish packages.")  # Reindents the unchanged build-ops row.
    obsolete.unlink()
    write_skill("test-ops", "Run integration tests.", category="testing")
    note = _turn(_agent(), prompt, history)
    assert "Now available" in note and "    - publish-ops: Publish packages." in note
    assert "\nUpdated:\n    - test-ops: Run integration tests." in note
    assert "No longer available: old-ops" in note
    assert "build-ops" not in note
    assert _turn(_agent(), prompt, history) == ""

    deployed = write_skill("deploy-ops", "Deploy packages.")
    note = _turn(_agent(), prompt, history)
    assert "    - deploy-ops: Deploy packages." in note
    assert "Updated:" not in note  # Another availability change must not repeat the edit.
    assert _turn(_agent(), prompt, history) == ""  # Read the edit from the earlier notice.

    published.unlink()
    deployed.unlink()
    write_skill("old-ops", "Run old tasks.", category="legacy")
    note = _turn(_agent(), prompt, history)
    assert "skill names listed in the system prompt are accurate again" in note
    assert "Updated:" not in note
    assert _turn(_agent(), prompt, history) == ""

    write_skill("deploy-ops", "Deploy packages.")
    write_skill("test-ops", "Run tests.", category="testing")
    assert "\nUpdated:\n    - test-ops: Run tests." in _turn(_agent(), prompt, history)
    assert _turn(_agent(), prompt, history) == ""
