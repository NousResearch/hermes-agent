"""Real read-only timeline requests against temporary profile stores."""

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session


def _append_batch(store, session_id, messages):
    store.messages.append_batch(session_id, [NewMessage.from_live(message) for message in messages])


def _compact(store, session_id, messages):
    store.messages.compact(session_id, [NewMessage.from_live(message) for message in messages])


def _write_sql(store, sql, params=()):
    raw_holder(store)._execute_write(lambda conn: conn.execute(sql, params))


@pytest.fixture
def timeline_store(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli.web_routers.sessions import manage_router

    app = FastAPI()
    app.include_router(manage_router)
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, "timeline-root", "desktop")
        with TestClient(app) as client:
            yield db, client, home


def test_timeline_pages_project_human_prompts_without_tool_payloads(timeline_store):
    db, client, _ = timeline_store
    _append_batch(db, "timeline-root", [
        {"role": "user", "content": " First\n  prompt ", "timestamp": 200},
        {"role": "assistant", "content": "answer", "tool_calls": [
            {"id": "tool-1", "function": {"name": "terminal", "arguments": "x" * 10000}}]},
        {"role": "tool", "content": "secret tool payload" * 1000, "tool_call_id": "tool-1"},
        {"role": "user", "content": "é" * 150, "timestamp": 100},
    ])
    expected_ids = [row["id"] for row in transcript_rows(db, "timeline-root") if row["role"] == "user"]
    response = client.get("/api/sessions/timeline-root/timeline?limit=1")
    assert response.status_code == 200
    first = response.json()
    assert first["session_id"] == "timeline-root"
    assert first["profile"] == "default"
    assert first["entries"] == [{"row_id": expected_ids[0], "preview": "First prompt", "timestamp": 200}]
    assert first["pagination"]["total"] == 2
    assert first["pagination"]["returned"] == 1
    assert first["pagination"]["has_more"] is True
    second = client.get("/api/sessions/timeline-root/timeline", params={
        "after_row_id": first["pagination"]["next_cursor"], "limit": 1}).json()
    assert second["entries"][0]["row_id"] == expected_ids[1]
    assert len(second["entries"][0]["preview"]) == 120
    assert second["pagination"]["has_more"] is False
    assert second["pagination"]["next_cursor"] is None
    assert b"secret tool payload" not in response.content


@pytest.mark.parametrize("legacy", [False, True])
def test_compacted_timeline_and_jump_share_display_order_and_visibility(timeline_store, legacy):
    from agent.compaction.context_compressor import COMPRESSION_CONTINUATION_USER_CONTENT, SUMMARY_PREFIX, _SUMMARY_END_MARKER

    db, client, _ = timeline_store
    sid = "timeline-root"
    _append_batch(db, sid, [
        {"role": "user", "content": "old ask", "timestamp": 10},
        {"role": "assistant", "content": "old answer", "timestamp": 11},
        {"role": "user", "content": "retained ask", "timestamp": 12},
        {"role": "assistant", "content": "retained answer", "timestamp": 13},
    ])
    retained = transcript_rows(db, sid)[2:]
    _compact(db, sid, [
        {"role": "user", "content": SUMMARY_PREFIX + "summary", "_compressed_summary": True},
        *retained,
    ])
    _append_batch(db, sid, [
        {"role": "user", "content": "hidden ask", "display_kind": "hidden"},
        {"role": "user", "content": COMPRESSION_CONTINUATION_USER_CONTENT},
        {"role": "user", "content": "[IMPORTANT: Background process 12 completed]"},
        {"role": "user", "content": "[ASYNC DELEGATION BATCH COMPLETE] completed"},
        {"role": "user", "content": "A background subagent you dispatched earlier has finished."},
        {"role": "user", "content": SUMMARY_PREFIX + "handoff\n\n" + _SUMMARY_END_MARKER + "\n\nlive ask",
         "_compressed_summary": True, "display_kind": "hidden"},
        {"role": "assistant", "content": "live answer"},
        {"role": "user", "content": "rewound ask"},
    ])
    rewound_id = transcript_rows(db, sid)[-1]["id"]
    _write_sql(db, "UPDATE messages SET active = 0, compacted = 0 WHERE id = ?", (rewound_id,))
    if legacy:
        _write_sql(db, "UPDATE messages SET display_identity = NULL, display_order = NULL WHERE session_id = ?", (sid,))
    timeline = client.get(f"/api/sessions/{sid}/timeline").json()
    assert [entry["preview"] for entry in timeline["entries"]] == ["old ask", "retained ask", "live ask"]
    anchor = timeline["entries"][1]["row_id"]
    response = client.get(f"/api/sessions/{sid}/messages/around?row_id={anchor}&limit=2")
    assert response.status_code == 200
    jump = response.json()
    assert [row["content"] for row in jump["messages"]] == ["retained ask", "retained answer"]
    assert jump["pagination"]["has_older"] is True
    assert jump["pagination"]["has_newer"] is True
    live_id = timeline["entries"][-1]["row_id"]
    last = client.get(f"/api/sessions/{sid}/messages/around?row_id={live_id}").json()
    assert last["messages"][0]["display_content"] == "live ask"
    assert last["messages"][1]["content"] == "live answer"
    assert last["pagination"]["has_newer"] is False
    assert client.get(f"/api/sessions/{sid}/messages/around?row_id={rewound_id}").status_code == 404


def test_cursor_survives_compaction_between_pages(timeline_store):
    db, client, _ = timeline_store
    sid = "timeline-root"
    _append_batch(db, sid, [
        {"role": "user", "content": f"ask {i}", "timestamp": 100 - i} for i in range(4)
    ])
    first = client.get(f"/api/sessions/{sid}/timeline?limit=2").json()
    old_row_id = first["entries"][-1]["row_id"]
    retained = transcript_rows(db, sid)[1:]
    _compact(db, sid, retained)
    second = client.get(f"/api/sessions/{sid}/timeline", params={
        "limit": 2, "after_row_id": first["pagination"]["next_cursor"]}).json()
    assert [r["preview"] for r in first["entries"] + second["entries"]] == [f"ask {i}" for i in range(4)]
    assert second["pagination"]["total"] == 4
    assert second["pagination"]["has_more"] is False
    current = client.get(f"/api/sessions/{sid}/timeline").json()
    assert current["entries"][1]["row_id"] > old_row_id
    empty = client.get(f"/api/sessions/{sid}/timeline?after_row_id=99999").json()
    assert empty["entries"] == []
    assert empty["pagination"]["total"] == 4
    assert empty["pagination"]["has_more"] is False


def test_exact_owner_lineage_validation_and_bounded_jump(timeline_store):
    db, client, home = timeline_store
    sid = "timeline-root"
    db.sessions.end(sid, "compression")
    seed_session(db, "timeline-tip", "desktop", parent_session_id=sid)
    _append_batch(db, "timeline-tip", [
        {"role": "user", "content": "tip ask"},
        *[{"role": "assistant", "content": f"step {i}"} for i in range(130)],
        {"role": "user", "content": "last ask"},
        {"role": "assistant", "content": "last answer"},
    ])
    seed_session(db, "delegate", "tool", parent_session_id="timeline-tip")
    seed_messages(db, "delegate", {"role": "user", "content": "delegate ask"})
    seed_session(db, "foreign", "desktop")
    foreign, = seed_messages(db, "foreign", {"role": "user", "content": "foreign ask"})
    expected_sid = client.get(f"/api/sessions/{sid}/messages").json()["session_id"]
    first = client.get(f"/api/sessions/{sid}/timeline?limit=1").json()
    assert first["session_id"] == expected_sid == "timeline-tip"
    row_id = first["entries"][0]["row_id"]
    jump = client.get(f"/api/sessions/{sid}/messages/around?row_id={row_id}").json()
    assert jump["messages"][0]["id"] == row_id
    assert len(jump["messages"]) == jump["pagination"]["returned"] == 120
    assert jump["pagination"]["has_older"] is False
    assert jump["pagination"]["has_newer"] is True
    assert client.get(f"/api/sessions/{sid}/messages/around?row_id={foreign}").status_code == 404
    assert client.get(f"/api/sessions/{sid}/messages/around?row_id={row_id + 1}").status_code == 404
    assert client.get(f"/api/sessions/{sid}/messages/around?row_id={row_id}&limit=121").status_code == 422
    assert client.get(f"/api/sessions/{sid}/timeline?limit=501").status_code == 422
    assert client.get("/api/sessions/timeline-ro/timeline").status_code == 404
    assert client.get("/api/sessions/absent/timeline").status_code == 404
    work = home / "profiles" / "work"
    work.mkdir(parents=True)
    with open_persistence(profile_scope(home=work)) as other:
        seed_session(other, sid, "desktop")
        seed_messages(other, sid, {"role": "user", "content": "work ask"})
    for profile, expected in (("default", "tip ask"), ("work", "work ask"), ("default", "tip ask")):
        page = client.get(f"/api/sessions/{sid}/timeline?profile={profile}").json()
        assert page["profile"] == profile
        assert page["entries"][0]["preview"] == expected
    _write_sql(db, "UPDATE sessions SET profile_name = 'wrong-owner' WHERE id = 'timeline-tip'")
    assert client.get(f"/api/sessions/{sid}/timeline").status_code == 404
    assert client.get(f"/api/sessions/{sid}/messages/around?row_id={row_id}").status_code == 404


def test_rotated_lineage_timeline_lists_every_segment_and_jumps_into_ancestors(timeline_store):
    from agent.compaction.context_compressor import SUMMARY_PREFIX
    from persistence import SessionId
    from persistence.conversation.lineage import CompressionChild

    db, client, _ = timeline_store
    turns = [({"role": "user", "content": f"Prompt {n}", "timestamp": 10 * n},
              {"role": "assistant", "content": f"Answer {n}", "timestamp": 10 * n + 1}) for n in range(1, 5)]
    _append_batch(db, "timeline-root", [*turns[0], *turns[1]])
    for parent, child, tail, new in (("timeline-root", "timeline-mid", turns[1], turns[2]),
                                     ("timeline-mid", "timeline-tip", turns[2], turns[3])):
        handoff = [{"role": "user", "content": SUMMARY_PREFIX + "summary", "_compressed_summary": True}, *tail]
        db.lineage.publish_compression_child(parent, CompressionChild(session_id=SessionId(child), source="desktop"),
                                             [NewMessage.from_live(m) for m in handoff], require_compression_lease=False)
        _append_batch(db, child, list(new))

    display = client.get("/api/sessions/timeline-root/messages?include_compacted=true").json()["messages"]
    prompts = [(i, row["id"]) for i, row in enumerate(display) if str(row["content"]).startswith("Prompt")]
    timeline = client.get("/api/sessions/timeline-root/timeline").json()
    assert timeline["session_id"] == "timeline-tip"
    assert [e["preview"] for e in timeline["entries"]] == [f"Prompt {n}" for n in range(1, 5)]
    assert [e["row_id"] for e in timeline["entries"]] == [row_id for _, row_id in prompts]
    first = client.get("/api/sessions/timeline-root/timeline?limit=2").json()
    rest = client.get("/api/sessions/timeline-root/timeline", params={
        "limit": 2, "after_row_id": first["pagination"]["next_cursor"]}).json()
    assert first["entries"] + rest["entries"] == timeline["entries"]
    assert rest["pagination"]["total"] == 4 and rest["pagination"]["has_more"] is False
    offset, row_id = prompts[0]
    jump = client.get(f"/api/sessions/timeline-root/messages/around?row_id={row_id}&limit=3").json()
    assert [m["content"] for m in jump["messages"]] == ["Prompt 1", "Answer 1", "Prompt 2"]
    assert (jump["pagination"]["offset"], jump["pagination"]["total"]) == (offset, len(display))
    assert jump["pagination"]["has_older"] is False and jump["pagination"]["has_newer"] is True


def _rotate(db, parent, child, tail):
    from agent.compaction.context_compressor import SUMMARY_PREFIX
    from persistence import SessionId
    from persistence.conversation.lineage import CompressionChild

    handoff = [{"role": "user", "content": SUMMARY_PREFIX + "summary", "_compressed_summary": True, "timestamp": 1},
               *tail]
    db.lineage.publish_compression_child(parent, CompressionChild(session_id=SessionId(child), source="desktop"),
                                         [NewMessage.from_live(m) for m in handoff], require_compression_lease=False)


def _turn(text, at):
    return [{"role": "user", "content": text, "timestamp": at, "message_uid": f"ask-{text}"},
            {"role": "assistant", "content": f"reply {text}", "timestamp": at + 1, "message_uid": f"reply-{text}"}]


def _replace(db, sid, turns, mode="ARCHIVE_DROPPED"):
    from persistence.conversation.messages import ReplaceMode
    db.messages.replace_transcript(sid, [NewMessage.from_live(m) for m in turns], ReplaceMode[mode])


def _page_all(client, sid, limit):
    entries, cursor = [], 0
    for _ in range(10):
        page = client.get(f"/api/sessions/{sid}/timeline", params={"limit": limit, "after_row_id": cursor}).json()
        entries += page["entries"]
        assert page["pagination"]["total"] == 4
        assert page["pagination"]["has_more"] is (page["pagination"]["next_cursor"] is not None)
        if not page["pagination"]["has_more"]:
            return entries
        cursor = page["pagination"]["next_cursor"]
    raise AssertionError("paging never ended")


def test_rotated_lineage_pages_in_display_order_after_a_transcript_rewrite(timeline_store):
    db, client, _ = timeline_store
    a, b, c, d = (_turn(text, at) for text, at in (("A", 10), ("B", 20), ("C", 30), ("D", 40)))
    _append_batch(db, "timeline-root", a)
    _rotate(db, "timeline-root", "timeline-tip", a)
    _append_batch(db, "timeline-tip", [*b, *c, *d])
    before = client.get("/api/sessions/timeline-tip/timeline?limit=2").json()
    assert [e["preview"] for e in before["entries"]] == ["A", "B"]
    # A rewrite keeping the later prompts leaves the durable ids out of display order.
    _replace(db, "timeline-tip", [*a, {**b[0], "content": "edited", "message_uid": "ask-edited"}, b[1], *c, *d])
    whole = client.get("/api/sessions/timeline-tip/timeline").json()["entries"]
    assert [e["preview"] for e in whole] == ["A", "edited", "C", "D"]
    for limit in (1, 3):
        assert _page_all(client, "timeline-tip", limit) == whole
    # A cursor rewritten away starts again from the first prompt rather than skip any.
    stale = client.get("/api/sessions/timeline-tip/timeline", params={
        "limit": 2, "after_row_id": before["pagination"]["next_cursor"]}).json()
    assert stale["entries"] == whole[:2] and stale["pagination"]["has_more"] is True


def test_cursor_and_prompt_marks_survive_a_rotation_between_pages(timeline_store):
    from agent.compaction.context_compressor import SUMMARY_PREFIX

    db, client, _ = timeline_store
    a, b, c = _turn("A", 10), _turn("B", 20), _turn("C", 30)
    _append_batch(db, "timeline-root", [*a, *b, *c])
    first = client.get("/api/sessions/timeline-root/timeline?limit=2").json()
    assert [e["preview"] for e in first["entries"]] == ["A", "B"]
    # The rotation carries B into the child, so B's representative row moves; its cursor must not.
    _rotate(db, "timeline-root", "timeline-tip", [*b, *c])
    _append_batch(db, "timeline-tip", _turn("D", 40))
    rest = client.get("/api/sessions/timeline-root/timeline", params={
        "limit": 2, "after_row_id": first["pagination"]["next_cursor"]}).json()
    assert [e["preview"] for e in rest["entries"]] == ["C", "D"] and rest["pagination"]["has_more"] is False
    display = client.get("/api/sessions/timeline-tip/messages?include_compacted=true").json()["messages"]
    summary = next(m["id"] for m in display if str(m["content"]).startswith(SUMMARY_PREFIX))
    assert client.get(f"/api/sessions/timeline-tip/messages/around?row_id={summary}").status_code == 404


def test_lineage_jump_reads_one_snapshot_when_a_rewrite_lands_mid_read(timeline_store, monkeypatch):
    from persistence import MessageId, SessionId
    from persistence.sqlite.conversation._store import timeline

    db, client, _ = timeline_store
    _append_batch(db, "timeline-root", _turn("A", 10))
    _rotate(db, "timeline-root", "timeline-tip", _turn("A", 10))
    _append_batch(db, "timeline-tip", [*_turn("B", 20), *_turn("C", 30)])
    marks = {e["preview"]: e["row_id"] for e in client.get("/api/sessions/timeline-tip/timeline").json()["entries"]}
    original, rewrites = timeline._lineage_display_rows, []

    def rewrite_once(*args, **kwargs):
        shown = original(*args, **kwargs)
        if rewrites:
            _replace(db, "timeline-tip", *rewrites.pop())
        return shown

    monkeypatch.setattr(timeline, "_lineage_display_rows", rewrite_once)
    # The rewrite deletes the listed rows: only the pinned snapshot still has their payloads.
    rewrites.append(([*_turn("A", 10), *_turn("D", 40)], "PRESERVE_EXISTING_ARCHIVE"))
    page = db.messages.read_prompt_page(SessionId("timeline-tip"), MessageId(marks["C"]), limit=2)
    assert not rewrites and page is not None  # the old snapshot's whole page
    assert [m.as_wire_row()["content"] for m in page.messages] == ["C", "reply C"]
    assert page.offset + page.returned == page.total and page.has_newer is False
    marks["D"] = client.get("/api/sessions/timeline-tip/timeline").json()["entries"][-1]["row_id"]
    # Dropping the old rows (not archiving them) leaves the listed page without its payloads: read again.
    rewrites.append(([*_turn("A", 10), *_turn("F", 60)], "PRESERVE_EXISTING_ARCHIVE"))
    gone = client.get(f"/api/sessions/timeline-tip/messages/around?row_id={marks['D']}&limit=2")
    assert not rewrites and gone.status_code == 404  # never an empty success


def test_lineage_jump_ignores_appends_landing_mid_read(timeline_store, monkeypatch):
    from persistence import MessageId, SessionId
    from persistence.sqlite.conversation._store import timeline

    db, client, home = timeline_store
    _append_batch(db, "timeline-root", _turn("A", 10))
    _rotate(db, "timeline-root", "timeline-tip", _turn("A", 10))
    _append_batch(db, "timeline-tip", [*_turn("B", 20), *_turn("C", 30)])
    anchor = client.get("/api/sessions/timeline-tip/timeline").json()["entries"][1]["row_id"]
    original, appended = timeline._lineage_display_rows, []

    def append_each_read(*args, **kwargs):
        shown = original(*args, **kwargs)
        appended.append(len(appended))
        _append_batch(db, "timeline-tip", [{"role": "assistant", "content": f"live {len(appended)}", "timestamp": 90}])
        return shown

    monkeypatch.setattr(timeline, "_lineage_display_rows", append_each_read)
    with open_persistence_reader(home / "state.db") as reader:  # the route's store: nothing is pinned
        page = reader.messages.read_prompt_page(SessionId("timeline-tip"), MessageId(anchor), limit=2)
    assert appended and page is not None
    assert [m.as_wire_row()["content"] for m in page.messages] == ["B", "reply B"]
    assert page.has_newer is (page.offset + page.returned < page.total)


def test_timeline_sql_never_reads_tool_columns_or_writes(timeline_store, monkeypatch):
    import sqlite3
    from contextlib import contextmanager
    db, _, home = timeline_store
    _append_batch(db, "timeline-root", [
        {"role": "user", "content": [{"type": "text", "text": "multimodal ask"},
                                      {"type": "image_url", "image_url": {"url": "data:unused"}}]},
        {"role": "tool", "content": "unread tool result", "tool_calls": [{"unused": "payload"}]},
    ])
    with open_persistence_reader(home / "state.db") as reader:
        holder = raw_holder(reader)
        original = holder._read_ctx
        accesses = []

        def authorize(action, table, column, *_):
            if action == sqlite3.SQLITE_READ:
                accesses.append((table, column))
                if table == "messages" and column in {"tool_calls", "reasoning", "api_content", "codex_reasoning_items"}:
                    return sqlite3.SQLITE_DENY
            if action in {sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_INSERT, sqlite3.SQLITE_DELETE}:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        @contextmanager
        def guarded():
            with original() as conn:
                conn.set_authorizer(authorize)
                try:
                    yield conn
                finally:
                    conn.set_authorizer(None)

        monkeypatch.setattr(holder, "_read_ctx", guarded)
        page = reader.messages.read_session_timeline("timeline-root")
        assert page.entries[0].preview == "multimodal ask"
        assert page.total == 1
        assert accesses


def test_lineage_jump_never_returns_a_page_with_a_hole(timeline_store, monkeypatch):
    from persistence.sqlite.conversation._store import timeline

    db, client, _ = timeline_store
    a, b = ({"role": "user", "content": text, "timestamp": at, "message_uid": f"ask-{text}"}
            for text, at in (("A", 10), ("B", 20)))
    _append_batch(db, "timeline-root", [a, b, {"role": "assistant", "content": "D", "timestamp": 40,
                                                "message_uid": "reply-D"}])
    _rotate(db, "timeline-root", "timeline-tip", [b])
    anchor = client.get("/api/sessions/timeline-tip/timeline").json()["entries"][0]["row_id"]
    original, rewrites = timeline._lineage_display_rows, []

    def rewrite_each_read(*args, **kwargs):
        shown = original(*args, **kwargs)
        if len(rewrites) < 3:  # one jump's tries; each rewrite deletes a listed row after the anchor
            rewrites.append(len(rewrites))
            _replace(db, "timeline-tip", [b, {"role": "assistant", "content": f"C{len(rewrites)}", "timestamp": 30,
                                              "message_uid": f"c-{len(rewrites)}"}], "PRESERVE_EXISTING_ARCHIVE")
        return shown

    monkeypatch.setattr(timeline, "_lineage_display_rows", rewrite_each_read)
    jump = client.get(f"/api/sessions/timeline-tip/messages/around?row_id={anchor}&limit=10")
    assert len(rewrites) == 3 and jump.status_code == 200
    page = jump.json()["pagination"]
    display = [m["id"] for m in client.get("/api/sessions/timeline-tip/messages?include_compacted=true").json()["messages"]]
    returned = [m["id"] for m in jump.json()["messages"]]
    assert [m["content"] for m in jump.json()["messages"]] == ["A"]
    assert page["returned"] == len(returned) and page["offset"] == 0 and page["has_newer"] is True
    assert returned == display[page["offset"]:page["offset"] + len(returned)]  # no row without its predecessor


def test_lineage_jump_honors_tool_preview_chars(timeline_store):
    import json

    db, client, _ = timeline_store
    big_output = json.dumps({"output": "Z" * 9000 + "LINEAGE_TAIL", "exit_code": 0})
    ask = [{"role": "user", "content": "A", "timestamp": 10, "message_uid": "ask-A"},
           {"role": "assistant", "content": "", "timestamp": 11, "message_uid": "call-A", "tool_calls": [
               {"id": "c-a", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"run"}'}}]},
           {"role": "tool", "content": big_output, "tool_call_id": "c-a", "tool_name": "terminal", "timestamp": 12,
            "message_uid": "out-A"}]
    _append_batch(db, "timeline-root", ask)
    _rotate(db, "timeline-root", "timeline-tip", [])
    _append_batch(db, "timeline-tip", _turn("B", 20))
    anchor = client.get("/api/sessions/timeline-tip/timeline").json()["entries"][0]["row_id"]
    url = f"/api/sessions/timeline-tip/messages/around?row_id={anchor}&limit=10"

    whole = next(m for m in client.get(url).json()["messages"] if m["role"] == "tool")
    assert whole["content"] == big_output and "content_truncated" not in whole
    jump = client.get(url + "&tool_preview_chars=2048").json()
    assert jump["messages"][0]["content"] == "A"
    preview = next(m for m in jump["messages"] if m["role"] == "tool")
    assert preview["content_truncated"] is True
    assert preview["content_bytes"] == len(big_output.encode("utf-8"))
    assert preview["content_chars"] == len(big_output)
    assert "LINEAGE_TAIL" not in preview["content"]


def test_rotated_lineage_lists_the_request_once_and_jumps_like_messages_with_steers_holding_it(timeline_store):
    """Steer rows holding the turn's prompt, their words only in the sidecar (#132165), in a rotated lineage: the
    rail lists the request once, and a jump indexes the same list /messages pages."""
    from agent.prompt_builder import format_steer_marker

    db, client, _ = timeline_store
    a = _turn("A", 10)
    _append_batch(db, "timeline-root", a)
    _rotate(db, "timeline-root", "timeline-tip", a)
    _append_batch(db, "timeline-tip", [
        {"role": "user", "content": "do the thing", "timestamp": 20, "message_uid": "ask-request"},
        *({"role": "user", "content": "do the thing", "timestamp": 20, "display_kind": "steer",
           "api_content": format_steer_marker(words).lstrip()} for words in ("still working?", "anyone there?")),
        {"role": "assistant", "content": "done", "timestamp": 21}])

    ids = [m["id"] for m in client.get("/api/sessions/timeline-tip/messages?include_compacted=true").json()["messages"]]
    timeline = client.get("/api/sessions/timeline-tip/timeline")
    assert timeline.status_code == 200
    entries = timeline.json()["entries"]
    assert [e["preview"] for e in entries] == ["A", "do the thing"]
    at = ids.index(entries[1]["row_id"])
    jump = client.get(f"/api/sessions/timeline-tip/messages/around?row_id={entries[1]['row_id']}&limit=4").json()
    assert (jump["pagination"]["offset"], jump["pagination"]["total"]) == (at, len(ids))
    assert [m["id"] for m in jump["messages"]] == ids[at:at + 4]


@pytest.mark.parametrize("legacy", [False, True])
def test_adjacent_cursor_pages_cross_long_turn_without_gaps_after_compaction(timeline_store, legacy, monkeypatch):
    from persistence.sqlite.conversation._store import timeline
    db, client, _ = timeline_store
    sid = "timeline-root"
    rows = [{"role": "user", "content": "long turn", "timestamp": 1}]
    for i in range(150):
        rows.extend([
            {"role": "assistant", "content": f"step {i}", "timestamp": i + 2,
             "tool_calls": [{"id": f"call-{i}", "type": "function",
                             "function": {"name": "terminal", "arguments": "{}"}}]},
            {"role": "tool", "content": f"result {i}", "timestamp": i + 2,
             "tool_name": "terminal", "tool_call_id": f"call-{i}"},
        ])
    rows.extend([{"role": "user", "content": "last ask", "timestamp": 999},
                 {"role": "assistant", "content": "last answer", "timestamp": 1000}])
    _append_batch(db, sid, rows)
    original = transcript_rows(db, sid)
    hydrated = []
    decode = timeline._row_to_message_dict
    def counted(holder, row, *args, **kwargs):
        hydrated.append(row["id"])
        return decode(holder, row, *args, **kwargs)
    monkeypatch.setattr(timeline, "_row_to_message_dict", counted)
    if legacy:
        _write_sql(db, "UPDATE messages SET display_identity = NULL, display_order = NULL WHERE session_id = ?", (sid,))
    url = f"/api/sessions/{sid}/messages/around"
    def read(**params):
        hydrated.clear()
        response = client.get(url, params=params)
        assert response.status_code == 200, response.text
        page = response.json()
        assert len(hydrated) == len(page["messages"]) <= 120
        return page
    first = read(row_id=original[0]["id"])
    _compact(db, sid, original[100:])
    if legacy:
        _write_sql(db, "UPDATE messages SET display_identity = NULL, display_order = NULL WHERE session_id = ?", (sid,))
    second = read(after_cursor=first["pagination"]["last_cursor"])
    third = read(after_cursor=second["pagination"]["last_cursor"])
    combined = first["messages"] + second["messages"] + third["messages"]
    assert [m["content"] for m in combined] == [m["content"] for m in rows]
    assert first["pagination"]["has_older"] is False
    assert first["pagination"]["leading_prompt_row_id"] == original[0]["id"]
    assert third["pagination"]["has_newer"] is False
    assert second["pagination"]["leading_prompt_row_id"] == original[0]["id"]
    backward = read(before_cursor=third["pagination"]["first_cursor"])
    assert [m["content"] for m in backward["messages"]] == [m["content"] for m in second["messages"]]
    backward = read(before_cursor=backward["pagination"]["first_cursor"])
    assert [m["content"] for m in backward["messages"]] == [m["content"] for m in first["messages"]]
    assert backward["pagination"]["has_older"] is False
    assert read(after_cursor=third["pagination"]["last_cursor"])["messages"] == []
    assert read(before_cursor=first["pagination"]["first_cursor"])["messages"] == []


@pytest.mark.parametrize("params", [{}, {"row_id": 1, "after_cursor": 1},
                                     {"before_cursor": 1, "after_cursor": 1},
                                     {"before_cursor": 0}, {"after_cursor": 1, "limit": 121}])
def test_adjacent_history_page_addresses_are_exclusive_and_bounded(timeline_store, params):
    _, client, _ = timeline_store
    assert client.get("/api/sessions/timeline-root/messages/around", params=params).status_code == 422


def test_adjacent_cursor_pages_cross_rotated_lineage_and_refuse_foreign_boundary(timeline_store):
    db, client, _ = timeline_store
    _append_batch(db, "timeline-root", _turn("A", 10))
    _rotate(db, "timeline-root", "timeline-tip", _turn("A", 10))
    _append_batch(db, "timeline-tip", [*_turn("B", 20), *_turn("C", 30)])
    seed_session(db, "another-session", "desktop")
    _append_batch(db, "another-session", _turn("foreign", 40))
    foreign = transcript_rows(db, "another-session")[0]["id"]
    url = "/api/sessions/timeline-tip/messages/around"
    marks = client.get("/api/sessions/timeline-tip/timeline").json()["entries"]
    first = client.get(url, params={"row_id": marks[0]["row_id"], "limit": 2}).json()
    assert [row["content"] for row in first["messages"]] == ["A", "reply A"]
    second = client.get(url, params={"after_cursor": first["pagination"]["last_cursor"], "limit": 2}).json()
    expected = client.get("/api/sessions/timeline-tip/messages?include_compacted=true&order=oldest&limit=120").json()["messages"]
    assert [row["content"] for row in second["messages"]] == [row["content"] for row in expected[2:4]]
    backward = client.get(url, params={"before_cursor": second["pagination"]["first_cursor"], "limit": 2}).json()
    assert [row["content"] for row in backward["messages"]] == ["A", "reply A"]
    assert client.get(url, params={"after_cursor": foreign}).status_code == 404
