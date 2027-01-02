"""Regression tests for durable branch fork boundaries and first_branch_message across reloads (HADESK-472)."""

import json
import subprocess

from persistence.authority.bindings import local_session_id
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow, TitleSource
from persistence.sqlite.authority._mutation_publish import branch_in_transaction
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


def test_canonical_branch_persists_fork_after_row_id_and_first_branch_message_across_reload(tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    parent_id = local_session_id(str(tmp_path), "local", "req-parent")
    try:
        seed_session(db, parent_id, "desktop", title="Auth refactor")
        parent_msgs = [
            NewMessage(role="user", content="Parent opening prompt", timestamp=100.0),
            NewMessage(
                role="assistant",
                content="Checking files",
                tool_calls=({"id": "call_1", "function": {"name": "read_file", "arguments": "{}"}},),
                timestamp=101.0,
            ),
            NewMessage(role="tool", content="file contents", tool_call_id="call_1", tool_name="read_file", timestamp=102.0),
            NewMessage(role="assistant", content="Parent final reply", timestamp=103.0),
        ]
        db.messages.append_batch(parent_id, parent_msgs)
        receipt = {
            "profile_id": str(tmp_path),
            "principal_id": "local",
            "request_id": "req-parent",
            "route": f"local:{parent_id}",
            "session_id": parent_id,
            "entry": {"session_id": parent_id, "origin": {"platform": "local", "profile": "default"}},
            "policy": {"source": "desktop", "model": "test-model", "cwd": str(tmp_path)},
        }
        holder = db._bound_store().holder()
        def _run_branch(conn):
            conn.execute("INSERT INTO state_meta(key, value) VALUES(?, ?)", (POLICY_PREFIX + parent_id, json.dumps(receipt)))
            return branch_in_transaction(holder, conn, parent_id, {})[1]
        result = holder._execute_write(_run_branch)
        child_id = result["branched_session_id"]

        copied = db.messages.read_transcript(child_id, TranscriptRead(view=TranscriptView.ALL))
        assert len(copied) == 4
        expected_fork_after = int(copied[-1].id)

        # Append the branch's first new turn (and a second turn to confirm the FIRST new message wins).
        db.messages.append_batch(
            child_id,
            [
                NewMessage(role="user", content="Try passkeys instead of magic links", timestamp=500.0),
                NewMessage(role="assistant", content="Sure, let us compare passkeys.", timestamp=501.0),
                NewMessage(role="user", content="Second branch follow-up", timestamp=510.0),
            ],
        )
    finally:
        db.close()

    # Re-open fresh persistence handle (simulating full reload / restart).
    reopened = open_persistence(profile_scope(home=tmp_path))
    try:
        entries = reopened.sessions.list_sessions(
            SessionQuery(order=SessionOrder.LAST_ACTIVE, min_message_count=1),
            SessionWindow(limit=20, offset=0),
            compact_rows=True,
        )
        by_id = {str(entry.session.session_id): entry.as_list_row() for entry in entries}
        assert child_id in by_id
        row = by_id[child_id]
        assert row["_branched_from"] == parent_id
        assert row["fork_after_row_id"] == expected_fork_after
        assert row["first_branch_message"] == "Try passkeys instead of magic links"
        assert row["title_source"] == "derived"

        # Detail summary endpoint reads the same fields.
        detail = reopened.sessions.summary(child_id)
        assert detail is not None
        detail_row = detail.as_list_row()
        assert detail_row["fork_after_row_id"] == expected_fork_after
        assert detail_row["first_branch_message"] == "Try passkeys instead of magic links"
    finally:
        reopened.close()


def test_seeded_branch_persists_fork_after_row_id_and_survives_restamped_timestamps(monkeypatch, tmp_path):
    monkeypatch.setattr("hermes_cli.banner.prefetch_update_check", lambda: None)
    from tui_gateway import server

    project = tmp_path / "seeded-project"
    project.mkdir()
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    db = open_persistence(profile_scope(home=tmp_path))
    monkeypatch.setattr(server, "_get_db", lambda: db)
    monkeypatch.setattr(server, "_sessions", {})
    monkeypatch.setattr(server, "_load_cfg", dict)
    monkeypatch.setattr(server, "_profile_home", lambda *a: None)
    monkeypatch.setattr(server, "_resolve_model", lambda: "test-model")
    monkeypatch.setattr(server, "_enable_gateway_prompts", lambda: None)
    monkeypatch.setattr(server, "_schedule_agent_build", lambda *a: None)
    monkeypatch.setattr(server, "_schedule_session_cap_enforcement", lambda *a: None)
    monkeypatch.setattr(server, "_register_session_cwd", lambda *a: None)
    monkeypatch.setattr(server, "_project_info_for_cwd", lambda *a: None)

    # Inherited rows intentionally omit timestamps so SQLite stamps them at fork time (>= started_at).
    history = [
        {"role": "user", "content": "Parent seeded opening"},
        {"role": "assistant", "content": "Parent seeded reply"},
    ]
    try:
        seed_session(db, "parent-seed", "desktop", cwd=str(project))
        db.sessions.set_auto_title("parent-seed", "Seeded parent", source=TitleSource.LLM)
        created = server._methods["session.create"](
            "create",
            {
                "source": "desktop",
                "cwd": str(project),
                "parent_session_id": "parent-seed",
                "messages": history,
            },
        )
        assert "error" not in created, created
        sid = created["result"]["session_id"]
        child_id = created["result"]["stored_session_id"]

        seeded_rows = db.messages.read_transcript(child_id, TranscriptRead(view=TranscriptView.ALL))
        assert len(seeded_rows) == 2
        expected_fork_after = int(seeded_rows[-1].id)

        db.messages.append_batch(
            child_id,
            [NewMessage(role="user", content="Explore DuckDB backend")],
        )

        # session.history exposes fork_after_row_id alongside message row_ids.
        hist_resp = server._methods["session.history"]("hist", {"session_id": sid})
        assert "error" not in hist_resp, hist_resp
        assert hist_resp["result"]["fork_after_row_id"] == expected_fork_after

        entries = db.sessions.list_sessions(
            SessionQuery(order=SessionOrder.LAST_ACTIVE, min_message_count=1),
            SessionWindow(limit=20, offset=0),
            compact_rows=True,
        )
        child_row = next(e.as_list_row() for e in entries if str(e.session.session_id) == child_id)
        assert child_row["fork_after_row_id"] == expected_fork_after
        assert child_row["first_branch_message"] == "Explore DuckDB backend"
    finally:
        db.close()
