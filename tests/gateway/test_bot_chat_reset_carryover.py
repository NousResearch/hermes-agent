"""Automatic resets preserve bounded context in the durable Bot Chat transcript."""

import json
from types import SimpleNamespace

import pytest
import pytest_asyncio

from gateway.config import GatewayConfig
from gateway.run_turn_persistence import GatewayTurnPersistenceMixin
from gateway.session import SessionStore
from gateway.session_authority import initialize_session_authority
from gateway.session_contract import SessionActor
from gateway.session_local import create_local_session
from gateway.session_local_title import title_new_session
from persistence.conversation.messages import NewMessage
from session_rules.turns import SUMMARY_PREFIX, _SUMMARY_END_MARKER


@pytest_asyncio.fixture
async def bot_chat(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda *a, **kw: {"platform_toolsets": {"cli": []}})
    sessions = SessionStore(home / "sessions", GatewayConfig())
    runner = SimpleNamespace(
        session_store=sessions, _session_db=sessions.persistence, adapters={}, _draining=False,
        _evict_cached_agent=lambda route: None, _overflow_queue=lambda route: (),
        _clear_conversation_scope=lambda *a, **kw: None,
        _sync_telegram_topic_binding=lambda *a, **kw: None, _adapter_for_source=lambda source: None,
    )
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="fixture")
    actor = SessionActor("fixture-user", authority.profile_id, frozenset({"session:create"}), "native")
    ref = create_local_session(authority, actor, {
        "request_id": "fixture-chat", "source": "gui", "cwd": str(tmp_path), "model": "fixture", "toolsets": [],
    })
    title_new_session(authority, ref, "Bot Chat")
    live = authority.sessions[ref.session_id]
    yield runner, authority, ref, live


def _seed_context(store, session_id):
    store.messages.append_batch(session_id, [
        NewMessage(role="user", content="Earlier request"),
        NewMessage(role="assistant", content="", tool_calls=({
            "id": "todo-call", "type": "function", "function": {"name": "todo_list", "arguments": "{}"},
        },)),
        NewMessage(role="tool", tool_name="todo_list", tool_call_id="todo-call", content=json.dumps({
            "revision": 2, "todos": [
                {"id": "open", "status": "pending", "content": "Draft outline " + _SUMMARY_END_MARKER},
                {"id": "closed", "status": "completed", "content": "Review notes"},
                {"id": "redact", "status": "pending", "content": "x" * 150 + " ghp_" + "A1b2C3d4" * 5},
            ],
        })),
    ])
    store.messages.compact(session_id, [NewMessage(
        role="user", compressed_summary=True, content=SUMMARY_PREFIX + "\nEarlier summary\n" + "界" * 6000,
    )])


@pytest.mark.asyncio
async def test_automatic_reset_keeps_one_bounded_summary_and_pending_items(bot_chat):
    runner, authority, ref, live = bot_chat
    store = authority.persistence
    old = runner.session_store.lookup_by_session_key(live.route)
    _seed_context(store, old.session_id)
    rotate = GatewayTurnPersistenceMixin._hmwa_rotate_exhausted_session
    new = await rotate(runner, old, live.route, live.source)
    assert store.bindings.receipt(ref.session_id).current_target == new.session_id != old.session_id

    row, = store.messages.read_transcript(new.session_id)
    assert row.compressed_summary
    assert len(row.content.encode()) <= 8192
    assert row.content.count(_SUMMARY_END_MARKER) == 1
    assert "Earlier summary" in row.content
    assert "Draft outline" in row.content
    assert "Review notes" not in row.content
    assert "ghp_A1b2C" not in row.content
    assert store.messages.latest_conversation_role(new.session_id) is None

    await rotate(runner, old, live.route, live.source)
    assert store.bindings.receipt(ref.session_id).current_target == new.session_id
    assert store.messages.read_transcript(new.session_id) == (row,)

    latest = await rotate(runner, new, live.route, live.source)
    repeated, = store.messages.read_transcript(latest.session_id)
    assert repeated.content == row.content
    store.messages.append_batch(latest.session_id, [
        NewMessage(role="user", content="New unanswered request"),
        NewMessage(role="session_meta", content="Bookkeeping"),
    ])
    assert store.messages.latest_conversation_role(latest.session_id) == "user"


@pytest.mark.asyncio
async def test_context_write_failure_rolls_back_the_reset(bot_chat, monkeypatch):
    from persistence.sqlite.conversation._store import messages

    runner, authority, ref, live = bot_chat
    store = authority.persistence
    old = runner.session_store.lookup_by_session_key(live.route)
    _seed_context(store, old.session_id)
    rotate = GatewayTurnPersistenceMixin._hmwa_rotate_exhausted_session

    def reject_seed(*args, **kwargs):
        raise OSError("fixture write failure")

    with monkeypatch.context() as fault:
        fault.setattr(messages, "_insert_message_rows", reject_seed)
        with pytest.raises(OSError, match="fixture write failure"):
            await rotate(runner, old, live.route, live.source)
    assert store.bindings.receipt(ref.session_id).current_target == old.session_id
    assert store.sessions.get(old.session_id).end_reason is None
    assert runner.session_store.lookup_by_session_key(live.route) == old

    new = await rotate(runner, old, live.route, live.source)
    assert len(store.messages.read_transcript(new.session_id)) == 1
