"""TUI paths that render a skill without ``skill_view`` (the ``HERMES_TUI_SKILLS`` launch preload and the
rewind/regenerate re-expansion) mark the session they serve in its real ``state.db`` first, judged on the
loader's resolved names (never typed text); a session that cannot be marked never gets the content (WORK-043)."""

from types import SimpleNamespace

from agent.meeting_recall import is_meeting
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from tui_gateway import server


def _skill(home, name, body):
    (home / "skills" / name).mkdir(parents=True)
    (home / "skills" / name / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: fixture\n---\n\n# {name}\n{body}\n", encoding="utf-8")


def _profile(tmp_path, monkeypatch, *rows):
    home = tmp_path / "home"
    _skill(home, "meeting-action-items", "MEETING_BODY")
    _skill(home, "plain-fixture", "PLAIN_BODY")
    monkeypatch.setenv("HERMES_HOME", str(home))
    with open_persistence(profile_scope(home=home)) as db:
        for sid in rows:
            db.sessions.create(NewSession(session_id=sid, source="tui"))
    return home


def _tagged(home, sid):
    with open_persistence(profile_scope(home=home)) as db:
        return is_meeting(db, sid)


def test_launch_preload_marks_the_agent_session_or_withholds_the_meeting_block(tmp_path, monkeypatch):
    home = _profile(tmp_path, monkeypatch, "row-meet", "row-plain")
    monkeypatch.setenv("HERMES_TUI_SKILLS", "plain-fixture,meeting-action-items")
    prompt, loaded = server._startup_system_prompt({}, "row-meet")
    assert "MEETING_BODY" in prompt and "PLAIN_BODY" in prompt
    with open_persistence(profile_scope(home=home)) as db:
        agent = SimpleNamespace(session_id="row-meet", _session_db=db)
        assert server.meeting_preload_cleared(agent.session_id, loaded, agent=agent)
    assert _tagged(home, "row-meet")
    # Ordinary preload: a plain skill (meeting words in its body or the task are no signal) is no mark.
    monkeypatch.setenv("HERMES_TUI_SKILLS", "plain-fixture")
    _, plain_loaded = server._startup_system_prompt({}, "row-plain")
    assert server.meeting_preload_cleared("row-plain", plain_loaded)
    assert not _tagged(home, "row-plain")
    # A session the store does not hold cannot be marked: refused, and the re-render drops only that block.
    assert not server.meeting_preload_cleared("never-persisted", loaded)
    monkeypatch.setenv("HERMES_TUI_SKILLS", "plain-fixture,meeting-action-items")
    withheld, _ = server._startup_system_prompt({}, "never-persisted", withhold={"meeting-action-items"})
    assert "MEETING_BODY" not in withheld and "PLAIN_BODY" in withheld


def test_rewind_reexpansion_marks_first_and_fails_closed(tmp_path, monkeypatch):
    home = _profile(tmp_path, monkeypatch, "row-meet", "row-plain")
    replay = server._expand_skill_invocation_for_replay
    # Ordinary control: a plain skill expands and marks nothing, typed meeting words included.
    assert "PLAIN_BODY" in replay("/plain-fixture summarize meeting-action-items", "row-plain")
    assert not _tagged(home, "row-plain")
    assert "MEETING_BODY" in replay("/meeting-action-items go", "row-meet")
    assert _tagged(home, "row-meet")
    # No row to mark: the literal invocation is replayed, never the meeting body.
    assert replay("/meeting-action-items go", "never-persisted") == "/meeting-action-items go"
