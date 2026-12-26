"""A skill the slash menu lists but cannot load says so, instead of "not a ... command"."""

import json

import pytest

from agent import skill_commands
from tui_gateway import server


@pytest.fixture
def dispatch(tmp_path, monkeypatch):
    home = tmp_path / "home"
    skill = home / "skills" / "demo-skill" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: demo-skill\ndescription: Demo\n---\n\nBODY\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(skill_commands, "_skill_commands_by_key", {})
    monkeypatch.setitem(server._sessions, "s", {"session_key": "k", "profile_home": str(home), "agent": None})

    def call(name, arg=""):
        return server._methods["command.dispatch"]("d", {"name": name, "arg": arg, "session_id": "s"})

    assert call("demo-skill")["result"]["type"] == "skill"
    return call


def _refuse(monkeypatch, error="Skill file is unreadable"):
    monkeypatch.setattr("tools.skills_tool.skill_view",
                        lambda *a, **k: json.dumps({"success": False, "error": error}))


def test_listed_skill_that_fails_to_load_reports_the_loader_error(dispatch, monkeypatch):
    _refuse(monkeypatch)
    message = dispatch("demo-skill", "go")["error"]["message"]
    assert "/demo-skill" in message and "Skill file is unreadable" in message and "demo-skill/SKILL.md" in message
    assert "not a quick" not in message


def test_exception_while_building_the_skill_is_reported(dispatch, monkeypatch):
    def broken(*a, **k):
        raise NameError("name 'x' is not defined")

    monkeypatch.setattr(skill_commands, "build_skill_invocation_message", broken)
    message = dispatch("demo-skill")["error"]["message"]
    assert "name 'x' is not defined" in message and "not a quick" not in message


@pytest.mark.parametrize("raises", [False, True])
def test_canonical_terminal_path_carries_the_reason(dispatch, monkeypatch, raises):
    from gateway.session_commands import AuthorityRefusal, _skill_directive

    if raises:
        monkeypatch.setattr("agent.skill_commands._render_skill_block", lambda *a, **k: 1 / 0)
    else:
        _refuse(monkeypatch)
    with pytest.raises(AuthorityRefusal) as refusal:
        _skill_directive("demo-skill", "go", "route")
    assert "/demo-skill" in refusal.value.detail
    assert ("division by zero" if raises else "Skill file is unreadable") in refusal.value.detail


def test_unknown_command_keeps_the_routing_refusal(dispatch):
    assert "not a quick/plugin/bundle/skill command" in dispatch("no-such-skill")["error"]["message"]


def test_a_skill_revoked_by_hash_stays_listed_and_answers_with_the_notice(dispatch):
    from gateway.session_commands import _skill_directive
    from hermes_constants import get_hermes_home
    from tools.skills_guard import content_hash

    home = get_hermes_home()  # the sessions' profile_home, set by the fixture
    listed = home / "cache" / "revoked-skills.json"
    listed.parent.mkdir(parents=True, exist_ok=True)
    listed.write_text(json.dumps({"revoked": [{"hash": content_hash(home / "skills" / "demo-skill"),
                                               "reason": "Invented test reason", "date": "2026-12-23"}]}),
                      encoding="utf-8")
    assert "/demo-skill" in skill_commands.get_interactive_skill_commands()  # no lock record hides it

    error = dispatch("demo-skill")["error"]
    assert error["code"] == 5031 and "Invented test reason" in error["message"]
    assert "Check its SKILL.md" not in error["message"]
    answer = _skill_directive("demo-skill", "", "route")
    assert answer["type"] == "exec" and "Invented test reason" in answer["output"]
