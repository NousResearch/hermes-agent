"""``projects.save_reply``: the chat-side "Save to project" door on one assistant reply."""

from __future__ import annotations

from hermes_cli import projects_db as pdb
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages
from tui_gateway import server


def _live_session(monkeypatch, db, cwd):
    monkeypatch.setattr(server, "_get_db", lambda: db)
    monkeypatch.setattr(server, "_schedule_agent_build", lambda _sid: None)
    monkeypatch.setattr(server, "_schedule_session_cap_enforcement", lambda: None)
    monkeypatch.setattr(server, "_register_session_cwd", lambda _session: None)
    resp = server.handle_request({"id": "c", "method": "session.create", "params": {
        "cols": 96, "source": "desktop", "cwd": str(cwd), "cwd_explicit": True}})
    assert "result" in resp, resp
    sid = resp["result"]["session_id"]
    assert server._ensure_session_db_row(server._sessions[sid]) is not False
    return sid, server._submit_row_target_key(server._sessions[sid])


def _save(sid, **params):
    return server.handle_request({"id": "s", "method": "projects.save_reply",
                                  "params": {"session_id": sid, **params}})


def test_saved_reply_is_a_tool_free_snapshot_that_survives_later_turns(monkeypatch, tmp_path):
    folder = tmp_path / "tracker"
    folder.mkdir()
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key = _live_session(monkeypatch, db, folder)
    try:
        with pdb.connect_closing() as conn:
            pid = pdb.create_project(conn, name="Tracker", folders=[str(folder)])
        seed_messages(
            db, key,
            {"role": "user", "content": "What did the build log say?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "terminal", "arguments": '{"command": "cat build.log"}'}}]},
            {"role": "tool", "content": "TOOL-PAYLOAD 412 lines", "tool_call_id": "c1", "tool_name": "terminal"},
            {"role": "assistant", "content": "The build passed with 3 warnings."},
        )
        got = _save(sid, label="verdict")
        assert "result" in got, got
        src = got["result"]["source"]
        assert got["result"]["project"]["id"] == pid
        assert src["body"] == "The build passed with 3 warnings." and "TOOL-PAYLOAD" not in src["body"]
        assert src["origin_session_id"] == key and src["origin_message_id"]

        # The conversation moves on; the snapshot does not.
        seed_messages(db, key, {"role": "user", "content": "thanks"},
                      {"role": "assistant", "content": "A later reply."})
        with pdb.connect_closing() as conn:
            assert pdb.update_source(conn, pid, src["id"], body="The build passed (3 warnings, all lint).")
            kept = pdb.get_source(conn, pid, "verdict")
        assert kept.body == "The build passed (3 warnings, all lint)."
        assert kept.origin_message_id == src["origin_message_id"]

        # A named row must be an assistant reply with text: the tool row is refused.
        tool_row = next(r.as_wire_row() for r in db.messages.read_transcript(key)
                        if r.as_wire_row().get("role") == "tool")
        refused = _save(sid, message_id=tool_row["id"])
        assert refused.get("error", {}).get("code") == 5063, refused
    finally:
        server._sessions.pop(sid, None)
        db.close()
