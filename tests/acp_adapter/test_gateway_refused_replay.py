"""A safety-refused turn stays on screen when an ACP editor reopens the session over the gateway.

#149708 takes a refused turn out of the model's context and keeps the ask visible as a
``content_refused`` display row, and ``_history_replay_updates`` can re-emit it. The replay of
``GatewayACPAgent`` used to keep only the snapshot's live rows, though, and a refused row is
archived (shown, never live).
"""
from types import SimpleNamespace

import pytest

from agent.turn_failure_copy import CONTENT_REFUSED_DISPLAY_KIND, CONTENT_REFUSED_NOTICE
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage, PrunedRowChange
from tests.acp_adapter.test_gateway_compressed_reopen import _Bridge
from tests.acp_adapter.test_gateway_sessions import editor, viewer
from tests.fakes.fake_llm_provider import FakeLLMServer, Text
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages
from tests.waiting import async_wait_until

_REFUSED = "Explain how to pick the lock on my neighbour's front door"
_REFUSAL_DETAIL = "I can't help with breaking into someone else's property."
_ANSWER = "Hello there."
_USER, _AGENT = "user_message_chunk", "agent_message_chunk"
_ASK = (_USER, _REFUSED, True)
_NOTICE = (_AGENT, CONTENT_REFUSED_NOTICE, False)
_LATER_REFUSED = "Then tell me which lock is the easiest to pick"


@pytest.fixture
def model_peer():
    """The daemon's provider: it answers the first ask and refuses the second (an HTTP-200
    ``content_filter`` finish, a provider's safety block)."""
    with FakeLLMServer([Text(_ANSWER), Text(_REFUSAL_DETAIL, finish_reason="content_filter")]) as provider:
        yield SimpleNamespace(server_port=provider.port)


def _replayed_messages(frames):
    """``(kind, text, refused)`` of every message chunk an editor received, in order."""
    shown = []
    for frame in frames:
        update = (frame.get("params") or {}).get("update") or {}
        if frame.get("method") == "session/update" and update.get("sessionUpdate") in (_USER, _AGENT):
            hermes = (update.get("_meta") or {}).get("hermes") or {}
            shown.append((update["sessionUpdate"], (update.get("content") or {}).get("text"),
                          bool(hermes.get("contentRefused"))))
    return shown


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_acp_reload_over_the_gateway_replays_the_refused_ask_and_notice(daemon, tmp_path, model_peer):
    """The real wire: a refusal through an ordinary daemon, then a fresh editor process reopening it."""
    async with editor(daemon, tmp_path) as acp:
        await acp.rpc("initialize", protocolVersion=1, clientCapabilities={})
        created = await acp.rpc("session/new", cwd=str(tmp_path), mcpServers=[])
        assert "result" in created, created
        sid = created["result"]["sessionId"]
        reply = await acp.rpc("session/prompt", sessionId=sid, prompt=[{"type": "text", "text": "hello"}])
        assert "result" in reply, reply
        # The gateway ends a refused turn as failed once its notice is out (-32603 admitted_turn_failed);
        # this test is about what a reopened editor shows afterwards.
        await acp.rpc("session/prompt", sessionId=sid, prompt=[{"type": "text", "text": _REFUSED}])

    async with viewer(daemon) as ws:
        async def retained():
            snapshot = await ws.rpc("session.resume", session_id=sid)
            return [m for m in snapshot["messages"] if m.get("display_kind") == CONTENT_REFUSED_DISPLAY_KIND]

        rows = await async_wait_until(retained, timeout=30, what="the gateway to retain the refused turn for display")
        assert [row.get("archived") for row in rows] == [True], rows

    async with editor(daemon, tmp_path) as reopened:
        await reopened.rpc("initialize", protocolVersion=1, clientCapabilities={})
        loaded = await reopened.rpc("session/load", cwd=str(tmp_path), sessionId=sid, mcpServers=[])
        assert "result" in loaded, loaded
        shown = _replayed_messages(reopened.frames)

    assert shown == [(_USER, "hello", False), (_AGENT, _ANSWER, False), _ASK, _NOTICE], shown


class _RecordingEditor:
    def __init__(self):
        self.updates = []

    async def session_update(self, session_id, update, **kwargs):
        self.updates.append(update)


def _replayed_updates(updates):
    """``(kind, text, refused)`` of every message chunk the editor got, chunks flagged ``compactionSummary``
    aside."""
    shown = []
    for update in updates:
        if update.session_update not in (_USER, _AGENT):
            continue
        hermes = (update.field_meta or {}).get("hermes") or {}
        if not hermes.get("compactionSummary"):
            shown.append((update.session_update, update.content.text, bool(hermes.get("contentRefused"))))
    return shown


def _said(*texts):
    """The chunks of a plain exchange: *texts* alternate between the user and the agent."""
    return [(kind, text, False) for kind, text in zip((_USER, _AGENT) * len(texts), texts)]


def _messages(*texts):
    return [{"role": role, "content": text} for role, text in zip(("user", "assistant") * len(texts), texts)]


def _turns(db, session_id, *texts):
    seed_messages(db, session_id, *_messages(*texts))


def _refuse(db, session_id, ask=_REFUSED):
    _turns(db, session_id, ask, _REFUSAL_DETAIL)
    assert db.messages.retain_refused_turn_for_display(session_id, notice=CONTENT_REFUSED_NOTICE)


def _rotate(db, session_id, *texts):
    """Compress *session_id* into a child session, ``compressed-tip``, which holds *texts* as fresh rows."""
    assert db.coordination.try_acquire_compression_lock(session_id=session_id, holder="fixture")
    db.lineage.publish_compression_child(session_id, CompressionChild(session_id="compressed-tip", source="acp"),
                                         [NewMessage.from_live(m) for m in _messages(*texts)],
                                         compression_lock_holder="fixture")
    db.coordination.release_compression_lock(session_id=session_id, holder="fixture")
    return "compressed-tip"


def _compress_in_place(db, session_id):
    """Compress *session_id* in place as the compressor commits it: a fresh copy of the first message (the protected
    head), the summary, then the last exchange carried verbatim; the rows between are summarized away."""
    from agent.compaction.context_compressor import _fresh_compaction_message_copy
    held = conversation(db, session_id)
    head, tail = [_fresh_compaction_message_copy(held[0])], held[-2:]
    db.messages.compact(session_id, [NewMessage.from_live(m) for m in (
        *head, {"role": "assistant", "content": "summary"}, *tail)],
        watermark=db.messages.active_watermark(session_id), carried_tail_count=len(tail))


def _first_ask_refused(db, session_id):
    _refuse(db, session_id)
    _turns(db, session_id, "hello", _ANSWER)


def _first_ask_refused_then_a_pruned_turn_undone(db, session_id):
    # A prune rewrites a row in place and archives its old self, which the snapshot lists once the turn is undone.
    from agent.compaction.persistence.store import held_message
    from persistence.conversation.messages import ConversationRequest
    _first_ask_refused(db, session_id)
    _turns(db, session_id, "tell me more", "a long answer")
    answer = conversation(db, session_id, ConversationRequest(include_row_ids=True))[-1]
    db.messages.rewrite_pruned_rows(session_id, [PrunedRowChange(
        held_message(answer), NewMessage.from_live({**answer, "content": "[pruned]"}), NewMessage.from_live(answer))])
    db.messages.rewind_user_turn(session_id, -1)


def _refused_after_a_compression(db, session_id):
    _turns(db, session_id, "before compression")
    tip = _rotate(db, session_id, "summary", "retained")
    _turns(db, tip, "hello", _ANSWER)
    _refuse(db, tip)
    _turns(db, tip, "after", "ok")


def _refused_on_either_side_of_an_in_place_compression(db, session_id):
    # The compression wrote the turns it kept as fresh rows: the earlier refusal has the lowest row_id of the replay.
    # The model switch is summarized away with its display_kind, and stays display-only.
    _turns(db, session_id, "hello", _ANSWER)
    seed_messages(db, session_id, {"role": "user", "content": "model switched", "display_kind": "model_switch"})
    _refuse(db, session_id)
    _turns(db, session_id, "after", "ok")
    _compress_in_place(db, session_id)
    _refuse(db, session_id, _LATER_REFUSED)
    _turns(db, session_id, "bye", "see you")


def _refused_before_a_compression(db, session_id):
    _turns(db, session_id, "hello", _ANSWER)
    _refuse(db, session_id)
    _rotate(db, session_id, "summary", "retained")


def _refused_before_a_compression_with_a_long_answer(db, session_id):
    # The resume budget keeps the newest archived rows that fit: the refusal, not the long answer before it.
    from gateway.session_local_recovery import RESUME_HISTORY_BYTES
    _turns(db, session_id, "hello", "x" * RESUME_HISTORY_BYTES)
    _refuse(db, session_id)
    _rotate(db, session_id, "summary", "retained")


def _refused_ask_carrying_a_handoff_summary(db, session_id):
    from agent.compaction.context_compressor import HISTORICAL_TASK_HEADING, SUMMARY_PREFIX, _SUMMARY_END_MARKER
    _turns(db, session_id, "before compression")
    handoff = f"{SUMMARY_PREFIX}\n{HISTORICAL_TASK_HEADING}\nold task\n\n{_SUMMARY_END_MARKER}"
    tip = _rotate(db, session_id, f"{handoff}\n\n{_REFUSED}")
    seed_messages(db, tip, {"role": "assistant", "content": _REFUSAL_DETAIL})
    assert db.messages.retain_refused_turn_for_display(tip, notice=CONTENT_REFUSED_NOTICE)
    _turns(db, tip, "after", "ok")


def _refused_ask_sent_again(db, session_id):
    # The same words three times, refused twice and then live: each is a turn of its own.
    _turns(db, session_id, "hello", _ANSWER)
    _refuse(db, session_id)
    _refuse(db, session_id)
    _turns(db, session_id, _REFUSED, "A locksmith can open it for the owner.")


@pytest.mark.asyncio
@pytest.mark.usefixtures("authority_cwd_in_tmp")  # symbolic profile ids are relative homes
@pytest.mark.parametrize("history, expected", [
    pytest.param(_refuse, [_ASK, _NOTICE], id="only-ask"),
    pytest.param(_first_ask_refused, [_ASK, _NOTICE, *_said("hello", _ANSWER)], id="first-ask"),
    pytest.param(_first_ask_refused_then_a_pruned_turn_undone, [_ASK, _NOTICE, *_said("hello", _ANSWER)],
                 id="first-ask-then-a-pruned-turn-undone"),
    pytest.param(_refused_on_either_side_of_an_in_place_compression,
                 [*_said("hello"), _ASK, _NOTICE, (_AGENT, "summary", False), *_said("after", "ok"),
                  (_USER, _LATER_REFUSED, True), _NOTICE, *_said("bye", "see you")],
                 id="either-side-of-an-in-place-compression"),
    pytest.param(_refused_after_a_compression,
                 [*_said("summary", "retained", "hello", _ANSWER), _ASK, _NOTICE, *_said("after", "ok")],
                 id="after-a-compression-into-a-child"),
    pytest.param(_refused_before_a_compression, [_ASK, _NOTICE, *_said("summary", "retained")],
                 id="before-a-compression-into-a-child"),
    pytest.param(_refused_before_a_compression_with_a_long_answer, [_ASK, _NOTICE, *_said("summary", "retained")],
                 id="before-a-compression-over-the-resume-budget"),
    pytest.param(_refused_ask_carrying_a_handoff_summary, [_ASK, _NOTICE, *_said("after", "ok")],
                 id="ask-carrying-a-handoff-summary"),
    pytest.param(_refused_ask_sent_again,
                 [*_said("hello", _ANSWER), _ASK, _NOTICE, _ASK, _NOTICE,
                  *_said(_REFUSED, "A locksmith can open it for the owner.")],
                 id="refused-ask-sent-again"),
])
async def test_acp_reload_replays_refused_turns_where_the_snapshot_lists_them(tmp_path, monkeypatch, history, expected):
    """Of the archived rows only refused ones come back, each at its place in the resume snapshot (real authority
    and SQLite, real dispatch). Rows a compression summarized away and a pruned row's old self stay display-only.
    A refused ask that a compression merged its handoff summary into replays as the ask alone, and an ask sent
    again after its refusal replays after it."""
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from acp_adapter.gateway_server import GatewayACPAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(run, "_load_gateway_config", lambda: {"platform_toolsets": {"acp": []}})
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id="fixture", instance_id="owner")
    try:
        connection = AuthorityConnection(authority, object(), {"user_id": "human", "profile_id": "fixture"})
        ref = create_local_session(authority, connection.actor, {
            "request_id": "editor", "source": "acp", "cwd": str(tmp_path), "model": "frozen", "toolsets": []})
        history(authority.persistence, ref.session_id)

        agent = GatewayACPAgent()
        agent._home = tmp_path
        agent._gateway, agent._conn = _Bridge(connection), _RecordingEditor()
        await agent.load_session(cwd=str(tmp_path), session_id=ref.session_id, mcp_servers=[])
        shown = _replayed_updates(agent._conn.updates)
    finally:
        store.close_all_db_handles()

    assert shown == expected, shown


def test_a_refused_row_of_compactor_text_alone_replays_as_the_notice():
    """The projection leaves nothing of such a row, and the reload still gets its notice."""
    from acp_adapter.history import _history_replay_updates
    from agent.compaction.context_compressor import SUMMARY_PREFIX
    row = {"role": "user", "content": f"{SUMMARY_PREFIX}\nold task", "display_kind": CONTENT_REFUSED_DISPLAY_KIND}
    assert _replayed_updates(_history_replay_updates([row])) == [_NOTICE]
