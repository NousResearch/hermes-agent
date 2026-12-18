"""A message deleted from a compression child must stay gone from the conversation's display and lineage.

A rotation child carries copies of the parent's kept tail (same ``message_uid``). The display read
walks the whole compression lineage and hides a parent copy only when the child keeps a removed row
for it. Deleting a carried message in the child must also remove its ancestor copies across the
verified compression lineage (while never crossing an explicit ``/branch`` boundary).
"""

from __future__ import annotations

import copy

import pytest

from persistence.conversation.messages import DeleteMessageScope, NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from persistence.core.identity import MessageId, SessionId
from persistence.sqlite.conversation._store.compression import publish_compression_child
from persistence.sqlite.conversation._store.messages import (
    append_message,
    get_messages_as_conversation,
    get_resume_conversations,
)
from persistence.sqlite.conversation._store.sessions import create_session, get_session
from persistence_assembly import profile_scope
from tests.contracts._reference import open_reference_backend


@pytest.fixture()
def store(backend, scope_a):
    return backend.open(scope_a)


@pytest.fixture()
def db(store):
    return store.holder()


def _rotated(db):
    create_session(db, "parent", "cli", model="m")
    append_message(db, session_id="parent", role="user", content="keep me")
    append_message(db, session_id="parent", role="assistant", content="SECRET pasted by mistake")
    stored = [
        dict(r)
        for r in db._conn.execute(
            "SELECT id, role, content, message_uid FROM messages WHERE session_id='parent' ORDER BY id"
        )
    ]
    restored = get_messages_as_conversation(db, "parent")
    handoff = [
        {"role": "user", "content": "[CONTEXT COMPACTION] summary", "message_uid": "e" * 32},
        copy.copy(restored[1]),
    ]
    publish_compression_child(
        db,
        parent_session_id="parent",
        child_session_id="child",
        source="cli",
        messages=handoff,
        require_compression_lease=False,
        watermark=stored[-1]["id"],
    )
    append_message(db, session_id="child", role="user", content="later question")
    append_message(db, session_id="child", role="assistant", content="later answer")
    child = [
        dict(r)
        for r in db._conn.execute(
            "SELECT id, role, content, message_uid FROM messages WHERE session_id='child' ORDER BY id"
        )
    ]
    return stored, child


def _display_texts(db, sid):
    _model, display = get_resume_conversations(db, sid)
    return [m.get("content") for m in display]


def test_display_shows_the_carried_copy_once_before_any_delete(db):
    _rotated(db)
    texts = _display_texts(db, "child")
    assert texts.count("SECRET pasted by mistake") == 1, texts


def test_deleting_the_carried_copy_in_the_child_keeps_it_out_of_the_display_and_disk(store, db):
    parent_rows, child = _rotated(db)
    parent_target = next(r for r in parent_rows if r["content"] == "SECRET pasted by mistake")
    child_target = next(r for r in child if r["content"] == "SECRET pasted by mistake")

    result = store.messages.delete_message(
        SessionId("child"), MessageId(child_target["id"]), scope=DeleteMessageScope.MESSAGE
    )
    assert set(int(i) for i in result.deleted_ids) == {parent_target["id"], child_target["id"]}
    assert result.remaining_message_count == 3

    model = [m.get("content") for m in get_messages_as_conversation(db, "child")]
    assert "SECRET pasted by mistake" not in model, model

    texts = _display_texts(db, "child")
    assert "SECRET pasted by mistake" not in texts, f"deleted message is back in the display: {texts}"
    assert "keep me" in texts
    assert "later answer" in texts

    # Parent original row is gone from disk and parent message_count is updated
    left = db._conn.execute(
        "SELECT session_id FROM messages WHERE content = 'SECRET pasted by mistake'"
    ).fetchall()
    assert [r["session_id"] for r in left] == []
    parent_sess = get_session(db, "parent")
    assert parent_sess is not None
    assert parent_sess["message_count"] == 1


def test_multi_hop_compression_lineage_deletes_across_grandparent_and_parent(store, db):
    _parent_rows, child = _rotated(db)
    child_restored = get_messages_as_conversation(db, "child")
    secret_msg = next(m for m in child_restored if m.get("content") == "SECRET pasted by mistake")
    handoff2 = [
        {"role": "user", "content": "[CONTEXT COMPACTION] summary 2", "message_uid": "f" * 32},
        copy.copy(secret_msg),
    ]
    publish_compression_child(
        db,
        parent_session_id="child",
        child_session_id="grandchild",
        source="cli",
        messages=handoff2,
        require_compression_lease=False,
        watermark=child[-1]["id"],
    )
    append_message(db, session_id="grandchild", role="user", content="final question")
    gc_target = db._conn.execute(
        "SELECT id FROM messages WHERE session_id='grandchild' AND content='SECRET pasted by mistake'"
    ).fetchone()
    assert gc_target is not None

    result = store.messages.delete_message(
        SessionId("grandchild"), MessageId(int(gc_target["id"])), scope=DeleteMessageScope.MESSAGE
    )
    assert len(result.deleted_ids) == 3  # parent + child + grandchild copies

    left = db._conn.execute(
        "SELECT session_id FROM messages WHERE content = 'SECRET pasted by mistake'"
    ).fetchall()
    assert [r["session_id"] for r in left] == []
    texts = _display_texts(db, "grandchild")
    assert "SECRET pasted by mistake" not in texts
    assert "keep me" in texts
    assert "final question" in texts


def test_explicit_branch_delete_does_not_touch_parent(store, db):
    create_session(db, "orig", "cli", model="m")
    append_message(db, session_id="orig", role="user", content="shared secret", message_uid="u" * 32)
    create_session(
        db,
        "branch",
        "cli",
        model="m",
        parent_session_id="orig",
        model_config={"_branched_from": "orig"},
    )
    branch_id = append_message(db, session_id="branch", role="user", content="shared secret", message_uid="u" * 32)

    result = store.messages.delete_message(
        SessionId("branch"), MessageId(branch_id), scope=DeleteMessageScope.MESSAGE
    )
    assert [int(i) for i in result.deleted_ids] == [branch_id]

    orig_rows = db._conn.execute(
        "SELECT content FROM messages WHERE session_id='orig'"
    ).fetchall()
    assert [r["content"] for r in orig_rows] == ["shared secret"]


def test_reference_backend_lineage_delete_parity(tmp_path):
    with open_reference_backend() as backend:
        store = backend.open(profile_scope(home=tmp_path))
        parent_sid = SessionId("parent")
        child_sid = SessionId("child")
        store.sessions.create(NewSession(session_id=parent_sid, source="cli"))
        store.messages.append(parent_sid, NewMessage(role="user", content="keep me", message_uid="a" * 32))
        parent_secret = store.messages.append(
            parent_sid, NewMessage(role="assistant", content="SECRET pasted by mistake", message_uid="b" * 32)
        )
        store.sessions.end(parent_sid, reason="compression")
        store.sessions.create(NewSession(session_id=child_sid, source="cli", parent_session_id=parent_sid))
        store.messages.append(
            child_sid,
            NewMessage(
                role="user",
                content="[CONTEXT COMPACTION] summary",
                message_uid="e" * 32,
                compressed_summary=True,
            ),
        )
        child_secret = store.messages.append(
            child_sid, NewMessage(role="assistant", content="SECRET pasted by mistake", message_uid="b" * 32)
        )
        store.messages.append(child_sid, NewMessage(role="user", content="later question"))

        res = store.messages.delete_message(child_sid, child_secret, scope=DeleteMessageScope.MESSAGE)
        assert set(res.deleted_ids) == {parent_secret, child_secret}
        assert res.remaining_message_count == 2

        parent_remaining = store.messages.read_transcript(parent_sid, TranscriptRead(view=TranscriptView.ALL))
        assert [r.content for r in parent_remaining] == ["keep me"]

        resume = store.messages.read_resume_conversations(child_sid)
        display_texts = [m.content for m in resume.display]
        assert "SECRET pasted by mistake" not in display_texts
        assert "keep me" in display_texts
        assert "later question" in display_texts
