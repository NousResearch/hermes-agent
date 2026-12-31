"""A messaging chat whose turn no longer fits its model stays the same chat, as Desktop's does: same id, same
rows, the turn's own guidance and no "session auto-reset" claim. A conversation its sender cannot act on (a bot,
a webhook route, a person who may use neither /new nor /model) still moves to a fresh session, or it would fail
the same way forever (#9893). What wakes a kept chat by itself is paused with it."""
from contextlib import asynccontextmanager
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.run_heartbeat_acceptance import resolve_heartbeat_owner
from gateway.run_loop_acceptance import loop_tick_is_current
from gateway.session import AsyncSessionStore, SessionSource, SessionStore
from hermes_cli.heartbeat import HeartbeatManager
from hermes_cli.loops import LoopManager, dispatch_loop_command
from persistence_assembly import close_stores_under
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_messages

EXHAUSTED = {"failed": True, "compression_exhausted": True, "messages": []}


@asynccontextmanager
async def _chat(tmp_path, source, extra=None):
    """``(runner, entry, db, exhaust)`` of a chat with two stored rows; ``exhaust()`` settles a turn in it."""
    config = GatewayConfig(platforms={source.platform: PlatformConfig(enabled=True, extra=extra or {})})
    store = SessionStore(tmp_path / "sessions", config)
    runner = GatewayRunner(config)
    runner.session_store, runner._async_session_store = store, AsyncSessionStore(store)
    entry = store.get_or_create_session(source)
    db = store._persistence_for_session_id(entry.session_id)
    seed_messages(db, entry.session_id, {"role": "user", "content": "the plan"}, {"role": "assistant", "content": "noted"})

    async def exhaust(**result):
        return await runner._hmwa_compression_exhaustion_reset(
            {**EXHAUSTED, **result}, "Too long for this model.", entry, entry.session_key, source,
            MessageEvent(text="is it done?", source=source, message_id="m-1"))

    try:
        yield runner, entry, db, exhaust
    finally:
        close_stores_under(db.scope.profile_dir)


async def _assert_settled(chat, kept, **result):
    runner, entry, db, exhaust = chat
    before = transcript_rows(db, entry.session_id)
    response, after = await exhaust(**result)
    assert (after.session_id == entry.session_id) is kept
    assert (runner.session_store.lookup_by_session_key(entry.session_key).session_id == entry.session_id) is kept
    assert transcript_rows(db, entry.session_id) == before
    if kept:
        assert response == "Too long for this model."  # never announces a reset that did not happen
        assert db.sessions.get(entry.session_id).end_reason is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "kept"), [
    ({"platform": Platform.TELEGRAM, "chat_type": "dm"}, True),
    ({"platform": Platform.TELEGRAM, "chat_type": "dm", "thread_id": "9"}, True),
    ({"platform": Platform.DISCORD, "chat_type": "group"}, True),
    ({"platform": Platform.SLACK, "chat_type": "group", "is_bot": True}, False),
    ({"platform": Platform.DISCORD, "chat_type": "dm", "is_bot": True}, False),
    ({"platform": Platform.WEBHOOK, "chat_type": "webhook"}, False),
], ids=["dm", "topic", "group", "a-bot-in-a-group", "a-bots-dm", "webhook"])
async def test_only_a_chat_nobody_can_act_on_resets_when_it_runs_out_of_context(tmp_path, route, kept):
    async with _chat(tmp_path, SessionSource(chat_id="42", user_id="7", **route)) as chat:
        await _assert_settled(chat, kept)


@pytest.mark.asyncio
@pytest.mark.parametrize(("extra", "kept"), [
    ({"group_allow_admin_from": []}, False),
    ({"group_allow_admin_from": ["99"]}, False),
    ({"group_allow_admin_from": ["99"], "group_user_allowed_commands": ["compress", "status"]}, False),
    ({"group_allow_admin_from": ["99"], "group_user_allowed_commands": ["model"]}, True),
    ({"group_allow_admin_from": ["99"], "group_user_allowed_commands": ["new"]}, True),
    ({"group_allow_admin_from": ["7"]}, True),
    ({"allow_admin_from": ["99"]}, True),
], ids=["no-admins", "another-admin", "no-way-out-listed", "may-switch-model", "may-start-new", "is-admin", "only-dms-gated"])
async def test_a_chat_is_kept_only_for_a_sender_who_may_start_a_new_one_or_switch_the_model(tmp_path, extra, kept):
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="-42", chat_type="group", user_id="7")
    async with _chat(tmp_path, source, extra) as chat:
        await _assert_settled(chat, kept)


@pytest.mark.asyncio
async def test_the_sender_of_the_follow_up_that_failed_decides_not_the_first_one(tmp_path):
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="-42", chat_type="group", user_id="99")
    member = SessionSource(platform=Platform.TELEGRAM, chat_id="-42", chat_type="group", user_id="7")
    async with _chat(tmp_path, source, {"group_allow_admin_from": ["99"]}) as chat:
        await _assert_settled(chat, True)
        await _assert_settled(chat, False, queued_terminal_source=member)


@pytest.mark.asyncio
@pytest.mark.parametrize("unreadable", ["no-config", "unserved-profile", "raises"])
async def test_slash_access_that_cannot_be_read_resets(tmp_path, monkeypatch, unreadable):
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm", user_id="7")
    async with _chat(tmp_path, source) as chat:
        runner = chat[0]
        if unreadable == "no-config":
            runner.config = None
        elif unreadable == "unserved-profile":
            runner.config.multiplex_profiles = True
            source.profile = "gone"
        else:
            monkeypatch.setattr("gateway.run_turn_persistence.policy_for_runner_source", lambda *_a: 1 / 0)
        assert runner._keeps_exhausted_session(source, None, source) is False


@pytest.mark.asyncio
async def test_a_kept_chat_pauses_its_loop_says_so_once_and_drops_the_queued_run(tmp_path, monkeypatch):
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm", user_id="7")
    async with _chat(tmp_path, source) as chat:
        runner, entry, _db, exhaust = chat
        adapter = SimpleNamespace(send=AsyncMock(return_value=None))
        monkeypatch.setattr(runner, "_delivery_adapter_for", lambda _source: adapter)
        for sid in (entry.session_id, "another-chat"):
            dispatch_loop_command(LoopManager(sid), "1m check CI --forever")
        mgr = LoopManager(entry.session_id)
        assert mgr.fire_tick()
        queued = MessageEvent(text="wakeup", source=source, internal=True, message_id=json.dumps(["loop-tick", "r", mgr.state.queued_turn]))
        assert await loop_tick_is_current(runner, queued, entry.session_id)

        await exhaust()
        await exhaust()  # a person's next message fails too

        state = LoopManager(entry.session_id).state
        assert (state.status, state.prompt) == ("paused", "check CI")
        assert LoopManager("another-chat").is_active()
        assert not await loop_tick_is_current(runner, queued, entry.session_id)
        [notice] = [call.args[1] for call in adapter.send.await_args_list]
        assert "/loop resume" in notice

        dispatch_loop_command(LoopManager(entry.session_id), "resume")
        assert LoopManager(entry.session_id).is_active()


@pytest.mark.asyncio
async def test_a_kept_chat_pauses_a_heartbeat_an_older_version_saved(tmp_path):
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm", user_id="7")
    async with _chat(tmp_path, source) as chat:
        runner, entry, _db, exhaust = chat
        HeartbeatManager(entry.session_id).set("check CI", 600)
        beat = MessageEvent(text="beat", source=source, internal=True, message_id="beat-1")
        beat._heartbeat_session_id = entry.session_id
        assert await resolve_heartbeat_owner(runner, beat, entry)

        await exhaust()

        assert HeartbeatManager(entry.session_id).state.status == "paused"
        assert not await resolve_heartbeat_owner(runner, beat, entry)  # already queued: it does nothing
        # A quiet /loop run in the same chat carries the heartbeat marker, but answers to its own claim.
        beat.message_id = '["loop-tick","r","claim"]'
        assert await resolve_heartbeat_owner(runner, beat, entry)
