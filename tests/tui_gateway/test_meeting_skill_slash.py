"""TUI ``command.dispatch`` loading the meeting skill marks the session in its real ``state.db`` before
the content is returned, judged on the loader's resolved names (never typed text); a session that
cannot be marked gets a refusal, not the content (WORK-043)."""

from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from tui_gateway import server


def _skill(home, name, body):
    (home / "skills" / name).mkdir(parents=True)
    (home / "skills" / name / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: fixture\n---\n\n# {name}\n{body}\n", encoding="utf-8")


def test_tui_meeting_skill_marks_session_first_and_fails_closed(tmp_path, monkeypatch):
    home = tmp_path / "home"
    _skill(home, "meeting-action-items", "MEETING_BODY")
    _skill(home, "plain-fixture", "PLAIN_BODY")
    monkeypatch.setenv("HERMES_HOME", str(home))
    with open_persistence(profile_scope(home=home)) as db:
        db.sessions.create(NewSession(session_id="tui-row", source="tui"))

    def dispatch(sid, name, arg=""):
        return server.handle_request({"id": "d", "method": "command.dispatch",
                                      "params": {"session_id": sid, "name": name, "arg": arg}})

    def markers():
        with open_persistence(profile_scope(home=home)) as db:
            return [e.key for e in db.state_meta.list_prefix("meeting_recall:")]

    server._sessions["s-row"] = {"session_key": "tui-row", "profile_home": str(home), "agent": None}
    server._sessions["s-norow"] = {"session_key": "never-persisted", "profile_home": str(home), "agent": None}
    try:
        # Typed text naming the skill is not a load of it.
        plain = dispatch("s-row", "plain-fixture", "summarize meeting-action-items")
        assert "PLAIN_BODY" in plain["result"]["message"] and markers() == []
        for name, arg in (("meeting-action-items", ""), ("plain-fixture", "/meeting-action-items go")):
            reply = dispatch("s-row", name, arg)
            assert "MEETING_BODY" in reply["result"]["message"], reply
            assert len(markers()) == 1  # marked once, before the content was returned
        refused = dispatch("s-norow", "meeting-action-items")
        assert "result" not in refused and "meeting skill withheld" in refused["error"]["message"]
        assert len(markers()) == 1
    finally:
        server._sessions.pop("s-row", None)
        server._sessions.pop("s-norow", None)
