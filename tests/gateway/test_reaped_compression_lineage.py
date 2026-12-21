"""#172021: a rotating compression ends the routed parent with ``compression`` and repoints the live
agent at an unended descendant; inbound slash commands must not evict that turn. Genuine reaps still do."""

import pytest
from unittest.mock import AsyncMock, patch

from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner, _INTERRUPT_REASON_EVICTED
from gateway.run_inbound_reaped import reaped_session_id
from gateway.session import SessionStore
from persistence.conversation.sessions import NewSession

from tests.gateway.test_reaped_session_recovery import (
    _DeadReapedAgent, _make_runner, _occupy_turn_slot, _source, _store,
)


class _Agent(_DeadReapedAgent):
    def __init__(self, session_id):
        super().__init__()
        self.session_id = session_id


def _child(store, sid, parent, ended=None):
    store.persistence.sessions.create(NewSession(session_id=sid, source="telegram", parent_session_id=parent))
    if ended:
        store.persistence.sessions.end(sid, ended)


def _setup(tmp_path, chat):
    store = _store(tmp_path)
    src = _source(chat)
    entry = store.get_or_create_session(src)
    return store, src, entry.session_id, store._generate_session_key(src)


def _lineage(store, parent, *children):
    """parent -> c1 -> c2 ...; all but the last end with compression."""
    store.persistence.sessions.end(parent, "compression")
    prev = parent
    for i, sid in enumerate(children):
        _child(store, sid, prev, "compression" if i < len(children) - 1 else None)
        prev = sid


async def _send(runner, src, text):
    cold = AsyncMock(return_value="COLD")
    with (
        patch.object(GatewayRunner, "_handle_message_with_agent", cold),
        patch.object(GatewayRunner, "_run_post_turn_hooks", AsyncMock()),
        patch.object(GatewayRunner, "_clear_durable_active_turn", AsyncMock()),
        patch.object(GatewayRunner, "_persist_active_agents", lambda self: None),
        patch.object(GatewayRunner, "_handle_status_command", AsyncMock(return_value="STATUS")),
        patch.object(GatewayRunner, "_handle_context_command", AsyncMock(return_value="CONTEXT")),
    ):
        return await runner._handle_message(MessageEvent(text=text, message_type=MessageType.TEXT, source=src)), cold


@pytest.mark.asyncio
@pytest.mark.parametrize("hops", [1, 2, 3])
@pytest.mark.parametrize("cmd", ["/status", "/context", "/help", "/usage"])
async def test_slash_after_rotation_keeps_turn(tmp_path, hops, cmd):
    store, src, parent, key = _setup(tmp_path, f"c{hops}{cmd[1:]}")
    kids = [f"{parent}_k{i}" for i in range(hops)]
    _lineage(store, parent, *kids)
    runner = _make_runner(store)
    agent = _Agent(kids[-1])
    _occupy_turn_slot(runner, key, agent)
    gen = runner._current_session_run_generation(key)

    result, cold = await _send(runner, src, cmd)

    assert agent.interrupts == []
    assert runner._peek_session_state(key).turn.agent is agent
    assert runner._current_session_run_generation(key) == gen
    assert cold.await_count == 0
    if cmd in ("/status", "/context"):
        assert result in ("STATUS", "CONTEXT")


@pytest.mark.parametrize("reason", ["ws_orphan_reap", "session_reset", "agent_close"])
def test_genuine_end_still_reaped(tmp_path, reason):
    store, _src, sid, key = _setup(tmp_path, "g" + reason)
    store.persistence.sessions.end(sid, reason)
    runner = _make_runner(store)
    _occupy_turn_slot(runner, key, _Agent(sid))
    assert reaped_session_id(runner, key) == sid


@pytest.mark.asyncio
async def test_genuine_reap_evicts_and_interrupts_on_slash(tmp_path):
    store, src, sid, key = _setup(tmp_path, "evict")
    store.persistence.sessions.end(sid, "ws_orphan_reap")
    runner = _make_runner(store)
    agent = _Agent(sid)
    _occupy_turn_slot(runner, key, agent)
    gen = runner._current_session_run_generation(key)
    await _send(runner, src, "/status")
    assert agent.interrupts == [_INTERRUPT_REASON_EVICTED]
    assert runner._current_session_run_generation(key) != gen


def _reaped_with(tmp_path, chat, build):
    store, _src, parent, key = _setup(tmp_path, chat)
    live = build(store, parent)
    runner = _make_runner(store)
    _occupy_turn_slot(runner, key, _Agent(live))
    return reaped_session_id(runner, key), parent


def test_child_also_ended_is_reaped(tmp_path):
    def build(store, parent):
        store.persistence.sessions.end(parent, "compression")
        _child(store, parent + "_c", parent, "ws_orphan_reap")
        return parent + "_c"
    assert _reaped_with(tmp_path, "ce", build)[0]


def test_second_hop_ended_is_reaped(tmp_path):
    def build(store, parent):
        _lineage(store, parent, parent + "_a", parent + "_b")
        store.persistence.sessions.end(parent + "_b", "agent_close")
        return parent + "_b"
    assert _reaped_with(tmp_path, "ce2", build)[0]


def test_missing_child_row_is_reaped(tmp_path):
    def build(store, parent):
        store.persistence.sessions.end(parent, "compression")
        return parent + "_ghost"
    assert _reaped_with(tmp_path, "mc", build)[0]


def test_unrelated_child_is_reaped(tmp_path):
    def build(store, parent):
        store.persistence.sessions.end(parent, "compression")
        _child(store, "other-root", None)
        _child(store, "other-child", "other-root")
        return "other-child"
    assert _reaped_with(tmp_path, "un", build)[0]


def test_non_compression_ancestor_is_reaped(tmp_path):
    def build(store, parent):
        store.persistence.sessions.end(parent, "compression")
        _child(store, parent + "_a", parent, "session_reset")
        _child(store, parent + "_b", parent + "_a")
        return parent + "_b"
    assert _reaped_with(tmp_path, "nc", build)[0]


def test_parent_not_compression_ended_is_reaped(tmp_path):
    def build(store, parent):
        store.persistence.sessions.end(parent, "session_reset")
        _child(store, parent + "_a", parent)
        return parent + "_a"
    assert _reaped_with(tmp_path, "pr", build)[0]


def test_chain_walk_is_bounded(tmp_path):
    store, _src, parent, key = _setup(tmp_path, "deep")
    store.persistence.sessions.end(parent, "compression")
    prev = parent
    for i in range(40):
        _child(store, f"{parent}_d{i}", prev, "compression" if i < 39 else None)
        prev = f"{parent}_d{i}"
    assert store._is_live_compression_descendant(parent, prev, key) is False
    assert store._is_live_compression_descendant(parent, f"{parent}_d5", key) is False  # ended


def test_cycle_does_not_loop(tmp_path, monkeypatch):
    """FK constraints forbid a cyclic DB, so feed the walk corrupted rows directly."""
    from types import SimpleNamespace as NS
    store, _src, parent, key = _setup(tmp_path, "cyc")

    def row(parent_id, end):
        return NS(end_reason=end, parent_session_id=parent_id, as_session_row=dict)
    rows = {parent: row(None, "compression"), "cy-a": row("cy-b", "compression"), "cy-b": row("cy-a", None)}
    calls = []

    def owned(sid, key=None):
        calls.append(sid)
        return True, rows.get(sid)
    monkeypatch.setattr(store, "_owned_row", owned)
    assert store._is_live_compression_descendant(parent, "cy-b", key) is False
    assert len(calls) < 10


@pytest.mark.asyncio
async def test_real_status_reports_live_agent_on_child(tmp_path):
    """Unmocked /status after rotation reads the live agent and the child session, not 'Agent Running: No'."""
    store, src, parent, key = _setup(tmp_path, "real")
    _lineage(store, parent, parent + "_k")
    runner = _make_runner(store)
    agent = _Agent(parent + "_k")
    _occupy_turn_slot(runner, key, agent)
    gen = runner._current_session_run_generation(key)
    with patch.object(GatewayRunner, "_persist_active_agents", lambda self: None):
        result, _ = await _send_real(runner, src, "/status")
    assert agent.interrupts == []
    assert runner._current_session_run_generation(key) == gen
    assert runner._peek_session_state(key).turn.agent is agent
    assert "Agent Running" in result and "No" not in result.split("Agent Running")[1].splitlines()[0]
    assert parent + "_k" in result


async def _send_real(runner, src, text):
    with (
        patch.object(GatewayRunner, "_run_post_turn_hooks", AsyncMock()),
        patch.object(GatewayRunner, "_clear_durable_active_turn", AsyncMock()),
    ):
        return await runner._handle_message(MessageEvent(text=text, message_type=MessageType.TEXT, source=src)), None


# -- publish window (live == routed) and lineage-edge strictness ---------------------------------

def _publish(store, parent, child_id, *, release=False, model_config=None):
    """Real atomic ``publish_compression_child`` under a held compression lease."""
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    sessions = store.persistence
    assert sessions.coordination.try_acquire_compression_lock(session_id=parent, holder="h", ttl_seconds=60)
    sessions.lineage.publish_compression_child(
        parent, CompressionChild(session_id=child_id, source="telegram", system_prompt="p",
                                 model_config=model_config or {}),
        [NewMessage.from_live({"role": "user", "content": "summary"})], compression_lock_holder="h")
    if release:
        sessions.coordination.release_compression_lock(session_id=parent, holder="h")


@pytest.mark.asyncio
async def test_status_between_publish_and_session_id_swap_keeps_turn(tmp_path):
    """DB committed (parent ended, child inserted, lease held) but ``agent.session_id`` is still the parent."""
    store, src, parent, key = _setup(tmp_path, "win")
    _publish(store, parent, parent + "_k")
    runner = _make_runner(store)
    agent = _Agent(parent)
    _occupy_turn_slot(runner, key, agent)
    gen = runner._current_session_run_generation(key)
    assert reaped_session_id(runner, key) is None
    await _send(runner, src, "/status")
    assert agent.interrupts == []
    assert runner._peek_session_state(key).turn.agent is agent
    assert runner._current_session_run_generation(key) == gen


def test_stale_agent_on_compressed_parent_without_lease_is_reaped(tmp_path):
    store, _src, parent, key = _setup(tmp_path, "stale")
    _publish(store, parent, parent + "_k", release=True)
    runner = _make_runner(store)
    _occupy_turn_slot(runner, key, _Agent(parent))
    assert reaped_session_id(runner, key) == parent


def test_publish_window_with_child_ended_is_reaped(tmp_path):
    store, _src, parent, key = _setup(tmp_path, "winend")
    _publish(store, parent, parent + "_k")
    store.persistence.sessions.end(parent + "_k", "agent_close")
    runner = _make_runner(store)
    _occupy_turn_slot(runner, key, _Agent(parent))
    assert reaped_session_id(runner, key) == parent


def test_publish_window_without_child_is_reaped(tmp_path):
    store, _src, parent, key = _setup(tmp_path, "winnochild")
    store.persistence.sessions.end(parent, "compression")
    assert store.persistence.coordination.try_acquire_compression_lock(session_id=parent, holder="h", ttl_seconds=60)
    runner = _make_runner(store)
    _occupy_turn_slot(runner, key, _Agent(parent))
    assert reaped_session_id(runner, key) == parent


@pytest.mark.parametrize("marker", ["_reset_from", "_branched_from", "_delegate_from"])
@pytest.mark.parametrize("window", [False, True])
def test_non_compression_child_marker_is_reaped(tmp_path, marker, window):
    store, _src, parent, key = _setup(tmp_path, "mk" + marker + str(window))
    child = parent + "_m"
    if window:
        _publish(store, parent, child, model_config={marker: parent})
    else:
        store.persistence.sessions.end(parent, "compression")
        store.persistence.sessions.create(NewSession(
            session_id=child, source="telegram", parent_session_id=parent, model_config={marker: parent}))
    runner = _make_runner(store)
    _occupy_turn_slot(runner, key, _Agent(parent if window else child))
    assert reaped_session_id(runner, key) == parent


def test_child_with_other_session_key_is_reaped(tmp_path):
    store, _src, parent, key = _setup(tmp_path, "wrongkey")
    store.persistence.sessions.end(parent, "compression")
    store.persistence.sessions.create(NewSession(
        session_id=parent + "_x", source="telegram", parent_session_id=parent,
        session_key="agent:main:telegram:dm:someone-else"))
    runner = _make_runner(store)
    _occupy_turn_slot(runner, key, _Agent(parent + "_x"))
    assert reaped_session_id(runner, key) == parent


def test_second_rotation_publish_window_on_descendant_is_preserved(tmp_path):
    store, _src, parent, key = _setup(tmp_path, "rot2win")
    child1 = parent + "_b"
    child2 = parent + "_c"
    _publish(store, parent, child1, release=True)
    # Second in-turn rotation published child2 under child1, lease on child1 still held, agent still on child1.
    _publish(store, child1, child2, release=False)
    runner = _make_runner(store)
    _occupy_turn_slot(runner, key, _Agent(child1))
    assert reaped_session_id(runner, key) is None
    # Once child1's lease is released without swapping onto child2, stale child1 is reapable.
    store.persistence.coordination.release_compression_lock(session_id=child1, holder="h")
    assert reaped_session_id(runner, key) == parent
