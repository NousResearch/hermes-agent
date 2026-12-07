"""kanban_show compact status view, ``limit`` and ``comments_after``.

A status question about a long-lived card ("is it blocked, what did the last
comments say") used to return the whole card: worker_context (parent handoffs
plus the comment thread) and the raw history, often 100+ KB, which spills out
of the context into a file the caller then has to page through. ``compact``
answers it with the card row and the newest few comments, runs and events,
and says how much it left out and how to read more.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

_NOTES = [f"note {i:02d} " + ("x" * 1500) for i in range(40)]


@pytest.fixture
def long_card(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "test-worker")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="long-lived card", body="opening post BODYMARK",
                             assignee="test-worker")
        for note in _NOTES:
            kb.add_comment(conn, tid, author="operator", body=note)
        for i in range(12):
            conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, outcome, summary, "
                "started_at, ended_at) VALUES (?, 'test-worker', 'done', 'crashed', ?, ?, ?)",
                (tid, f"attempt {i:02d}", 1000 + i, 1001 + i))
            kb._append_event(conn, tid, "heartbeat", {"note": f"hb {i}"})
        conn.commit()
        ids = [c.id for c in kb.list_comments(conn, tid)]
    finally:
        conn.close()
    return tid, ids


def _show(**args):
    from tools import kanban_tools as kt
    return kt._handle_show(args)


def test_compact_view_is_small_and_says_what_it_left_out(long_card):
    tid, ids = long_card
    full = _show(task_id=tid)
    raw = _show(task_id=tid, compact=True)
    d = json.loads(raw)
    assert "worker_context" not in d and "body" not in d["task"]
    assert "BODYMARK" not in raw
    assert [c["id"] for c in d["comments"]] == ids[-5:]
    assert d["comments"][-1]["body"] == _NOTES[-1]
    assert d["comments_omitted"] == len(ids) - 5
    assert len(d["runs"]) == 5 and d["runs_omitted"] >= 7
    assert len(d["events"]) == 5 and d["events_omitted"] > 0
    assert d["task"]["status"] and "block_kind" in d["task"]
    assert "5 of 40 comments" in d["note"] and "comments_after" in d["note"]
    assert len(raw) * 3 < len(full), (len(raw), len(full))


def test_compact_limit(long_card):
    tid, ids = long_card
    d = json.loads(_show(task_id=tid, compact=True, limit=2))
    assert [c["id"] for c in d["comments"]] == ids[-2:]
    assert len(d["runs"]) == 2 and len(d["events"]) == 2
    for bad in (0, 51, "many"):
        assert "limit must" in json.loads(_show(task_id=tid, compact=True, limit=bad))["error"]


def test_comments_after_returns_full_text_and_pages_forward(long_card):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    tid, ids = long_card
    long_body = "head " + ("y" * 5000) + " LAST LINE"
    with kbc.connect() as conn:
        kb.add_comment(conn, tid, author="reviewer", body=long_body)
    d = json.loads(_show(task_id=tid, comments_after=ids[-2], limit=1))
    assert [c["id"] for c in d["comments"]] == [ids[-1]]
    assert d["next_comments_after"] == ids[-1]
    d = json.loads(_show(task_id=tid, compact=True, comments_after=d["next_comments_after"]))
    assert [c["body"] for c in d["comments"]] == [long_body]
    assert d["next_comments_after"] is None
    assert d["comments_omitted"] == len(ids)
    err = json.loads(_show(task_id=tid, comments_after=1, include_all_comments=True))["error"]
    assert "not both" in err


def test_default_view_keeps_worker_context_and_counts_events(long_card):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    tid, _ = long_card
    with kbc.connect() as conn:
        total_events = len(kb.list_events(conn, tid))
    assert total_events > 50  # every comment and heartbeat is an event
    d = json.loads(_show(task_id=tid))
    assert "worker_context" in d and "BODYMARK" in d["task"]["body"]
    assert len(d["events"]) == 50 and d["events_omitted"] == total_events - 50
    d = json.loads(_show(task_id=tid, limit=3))
    assert len(d["events"]) == 3 and d["events_omitted"] == total_events - 3
    assert len(d["runs"]) == 3 and "worker_context" in d


def test_schema_steers_status_reads_to_compact():
    from tools.kanban_tools_schemas import KANBAN_SHOW_SCHEMA
    props = KANBAN_SHOW_SCHEMA["parameters"]["properties"]
    assert props["compact"]["type"] == "boolean"
    assert props["limit"]["type"] == "integer" and props["limit"]["maximum"] == 50
    assert props["comments_after"]["type"] == "integer"
    assert "compact=true" in KANBAN_SHOW_SCHEMA["description"]
