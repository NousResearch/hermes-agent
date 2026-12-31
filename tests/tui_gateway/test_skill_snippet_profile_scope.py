"""A skill started as a slash command or replayed by a rewind runs its inline-shell snippets with the
session profile's own values: ``command.dispatch`` binds only the profile's home around its stages, and a
variable in ``terminal.env_passthrough`` cannot be resolved without the profile's secrets."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from tui_gateway import launch_profile_policy, server

SID = "snippet-scope"


def _home(home, value: str):
    skill = home / "skills" / "probe"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: probe\ndescription: Probe.\n---\n\nSaw: !`echo \"[$SHARED_SETTING][$PASSED_TOKEN]\"`\n", encoding="utf-8")
    (home / "skill-bundles").mkdir()
    (home / "skill-bundles" / "pack.yaml").write_text("name: pack\nskills: [probe]\n", encoding="utf-8")
    (home / "config.yaml").write_text(
        "skills:\n  inline_shell: true\nterminal:\n  env_passthrough: [PASSED_TOKEN]\n", encoding="utf-8")
    (home / ".env").write_text(f"SHARED_SETTING={value}\nPASSED_TOKEN=tok-TEST-{value}\n", encoding="utf-8")
    return home


@pytest.fixture
def homes(tmp_path, monkeypatch):
    """The launch profile and served profile ``b``, both defining the same names, on a multi-profile host."""
    root = _home(tmp_path / "hermes_home", "launch")
    b = _home(root / "profiles" / "b", "b")
    monkeypatch.delenv("HERMES_BUNDLES_DIR", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("SHARED_SETTING", "launch")
    monkeypatch.setenv("PASSED_TOKEN", "tok-TEST-launch")
    monkeypatch.setattr(server, "_hermes_home", root)
    monkeypatch.setattr(server, "_served_profile_homes", set())
    monkeypatch.setattr(launch_profile_policy, "_snapshot", None)
    monkeypatch.setattr("agent.secret_scope._MULTIPLEX_ACTIVE", False)
    assert server._profile_home("b") == b  # the first served profile turns multi-profile hosting on
    yield {"launch": None, "b": str(b)}
    server._sessions.pop(SID, None)


@pytest.mark.parametrize("profile", ["launch", "b"])
@pytest.mark.parametrize("name,arg", [("probe", "go"), ("probe", "/probe go"), ("pack", "go")])
def test_slash_skill_snippet_sees_the_sessions_profile(homes, profile, name, arg):
    server._sessions[SID] = {"session_key": SID, "agent": None, "profile_home": homes[profile]}
    reply = server._methods["command.dispatch"](1, {"name": name, "arg": arg, "session_id": SID})
    assert f"Saw: [{profile}][tok-TEST-{profile}]" in reply["result"]["message"]


def test_sessionless_slash_skill_snippet_sees_the_named_profile(homes):
    reply = server._methods["command.dispatch"](1, {"name": "probe", "arg": "go", "profile": "b"})
    assert "Saw: [b][tok-TEST-b]" in reply["result"]["message"]


@pytest.mark.parametrize("profile", ["launch", "b"])
def test_rewind_replays_a_skill_with_the_sessions_profile(homes, monkeypatch, profile):
    """The rewind re-expands the skill before it checks the history, so an empty chat is enough here.
    Whether snippets run is the session profile's setting, not the launch profile's."""
    if profile == "b":
        (Path(homes["b"]).parents[1] / "config.yaml").write_text("skills:\n  inline_shell: false\n", encoding="utf-8")
    replayed = []
    expand = server._expand_skill_invocation_for_replay
    monkeypatch.setattr(server, "_expand_skill_invocation_for_replay",
                        lambda *args: replayed.append(expand(*args)) or replayed[-1])
    monkeypatch.setattr(server, "_ensure_active_session_slot", lambda *_: None)
    server._sessions[SID] = {
        "session_key": SID, "agent": None, "profile_home": homes[profile], "history": [],
        "history_lock": threading.Lock(), "running": False}
    reply = server._methods["prompt.submit"](
        1, {"session_id": SID, "text": "/probe go", "truncate_before_user_ordinal": 5})
    assert "error" in reply
    assert f"Saw: [{profile}][tok-TEST-{profile}]" in replayed[0]


def test_skill_without_snippets_loads_when_the_secret_manager_does_not_answer(homes, monkeypatch):
    def unavailable(_home):
        raise RuntimeError("secret manager unavailable")

    monkeypatch.setattr("hermes_cli.env_loader.hydrate_profile_secret_sources", unavailable)
    config = Path(homes["b"]) / "config.yaml"
    config.write_text("skills:\n  inline_shell: false\n", encoding="utf-8")
    server._sessions[SID] = {"session_key": SID, "agent": None, "profile_home": homes["b"]}
    reply = server._methods["command.dispatch"](1, {"name": "probe", "arg": "go", "session_id": SID})
    assert "Saw: !`echo" in reply["result"]["message"]


@pytest.mark.parametrize("text", ["just words", "/plan go", "/no-such-skill go"])
def test_rewind_of_anything_but_a_skill_never_waits_for_the_secret_manager(homes, monkeypatch, text):
    asked = []
    monkeypatch.setattr("hermes_cli.env_loader.hydrate_profile_secret_sources", asked.append)
    server._expand_skill_invocation_for_replay(text, SID, {"session_key": SID, "profile_home": homes["b"]})
    assert asked == []
    server._expand_skill_invocation_for_replay("/probe go", SID, {"session_key": SID, "profile_home": homes["b"]})
    assert asked == [Path(homes["b"])]
