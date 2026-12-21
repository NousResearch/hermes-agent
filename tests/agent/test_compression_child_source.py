"""A compression child is the same conversation as its parent: it keeps the parent's persisted source
(``--source tool``, ``oneshot``, an inherited ``kanban``) instead of degrading to ``agent.platform`` (#112550)."""

import types

import pytest

from agent import conversation_compression as cc
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def db(tmp_path):
    database = open_persistence(profile_scope(home=tmp_path))
    try:
        yield database
    finally:
        database.close()


def _agent(db, session_id):
    return types.SimpleNamespace(
        _session_db=db, persistence=db, session_id=session_id, platform="cli", model="m", _session_init_model_config=None,
        working_directory=None, _memory_manager=None, context_compressor=types.SimpleNamespace(),
        _flush_messages_to_session_db=lambda *a, **k: None, _persist_user_message_idx=None,
        _session_messages=None, _gateway_session_key=None, _cached_system_prompt="sys",
    )


def test_rotation_keeps_missing_effect_warning_replay_only(db):
    seed_session(db, "parent", "cli")
    calls = [{"id": key, "type": "function", "function": {"name": "terminal", "arguments": "{}"}} for key in ("a", "b")]
    seed_messages(db, "parent", {"role": "user", "content": "start"},
                  {"role": "assistant", "content": "", "tool_calls": calls, "finish_reason": "tool_calls"},
                  {"role": "tool", "tool_call_id": "b", "content": "receipt"}, {"role": "user", "content": "continue"})
    rows = [m.as_openai_message() for m in db.messages.read_resume_conversations("parent").model]
    notice, receipt = rows[2:4]
    assert notice["_projected_orphan"] and receipt["content"] == "receipt"
    agent = _agent(db, "parent")
    cc._publish_rotated_compaction(
        agent, rows, rows.copy(), new_system_prompt="sys", lease=types.SimpleNamespace(holder=None, ttl=60.0, watermark=None),
        old_session_id="parent", compressed_user_turn_outcome="none",
    )
    views = db.messages.read_resume_conversations(agent.session_id)
    assert [m.as_openai_message()["content"] for m in views.display if m.role == "tool"] == ["receipt"]
    assert [m.as_openai_message().get("tool_call_id") for m in views.model if m.as_openai_message().get("_projected_orphan")] == ["a"]
    assert receipt["message_uid"] and not notice.get("message_uid")


@pytest.mark.parametrize("parent_source", ["tool", "oneshot", "kanban"])
def test_compression_child_keeps_parent_source(db, parent_source):
    seed_session(db, "parent", parent_source)
    seed_messages(db, "parent", {"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"})
    agent = _agent(db, "parent")

    cc._publish_rotated_compaction(
        agent, [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}],
        [{"role": "user", "content": "[handoff]"}], new_system_prompt="sys",
        lease=types.SimpleNamespace(holder=None, ttl=60.0, watermark=None),
        old_session_id="parent", compressed_user_turn_outcome="none",
    )

    assert agent.session_id != "parent"
    assert session_row(db, agent.session_id)["source"] == parent_source
