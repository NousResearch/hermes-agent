"""A messaging chat that no longer fits its model stays only when a person's own switch to that model made it too
big: same chat, same rows, no reset notice, its wakes paused. Any other one moves to a fresh session (#9893, #137565)."""
from contextlib import asynccontextmanager
import json

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.model_switch_mark import mark_switch, note_answer
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.run_heartbeat_acceptance import resolve_heartbeat_owner
from gateway.run_loop_acceptance import LOOP_TICK_METADATA, loop_tick_is_current
from gateway.session import AsyncSessionStore, SessionSource, SessionStore
from gateway.session_results import execution_result
from hermes_cli.heartbeat import HeartbeatManager
from hermes_cli.loops import LoopManager, dispatch_loop_command
from persistence.conversation.usage import BillingRoute, UsageDelta
from persistence_assembly import close_stores_under
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_messages

ANSWERED = {"final_response": "done"}
DM = dict(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm", user_id="7")


class _Chat:
    """A chat *big* answered, on a real store; ``exhaust(model)`` settles a turn that did not fit *model*."""

    def __init__(self, tmp_path, source):
        self.path, self.source, self.replies = tmp_path / "sessions", source, []
        self.config = GatewayConfig(platforms={source.platform: PlatformConfig(enabled=True)})
        self.runner = GatewayRunner(self.config)
        self.restart()
        self.entry = self.store.get_or_create_session(source)
        self.key, self.sid = self.entry.session_key, self.entry.session_id
        self.db = self.store._persistence_for_session_id(self.sid)
        seed_messages(self.db, self.sid, {"role": "user", "content": "the plan"}, {"role": "assistant", "content": "noted"})
        self.answered_by("big")

    def restart(self):
        self.store = SessionStore(self.path, self.config)
        self.runner.session_store, self.runner._async_session_store = self.store, AsyncSessionStore(self.store)

    def answered_by(self, model):
        self.db.usage.queue_usage(self.sid, UsageDelta(api_call_count=1, route=BillingRoute(model, "custom")))
        self.db.usage.flush_usage()
        note_answer(self.runner, self.key, model, ANSWERED)

    def switch(self, model, source=None):
        mark_switch(self.runner, self.key, model, source or self.source)

    async def exhaust(self, model="small", **result):
        reply, after = await self.runner._hmwa_compression_exhaustion_reset(
            {"failed": True, "compression_exhausted": True, "messages": [], "model": model, **result}, "Too long.",
            self.store.lookup_by_session_key(self.key), self.key, self.source,
            MessageEvent(text="is it done?", source=self.source, message_id="m-1"))
        assert ("auto-reset" in reply) is (after.session_id != self.sid)
        self.replies.append(reply)
        return after.session_id == self.sid


@asynccontextmanager
async def _chat(tmp_path, **source):
    chat = _Chat(tmp_path, SessionSource(**{**DM, **source}))
    try:
        yield chat
    finally:
        close_stores_under(chat.db.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [{}, {"thread_id": "9"}, {"platform": Platform.DISCORD, "chat_type": "group"}],
                         ids=["dm", "topic", "group"])
async def test_a_chat_switched_to_a_model_too_small_for_it_stays_also_after_a_restart(tmp_path, source):
    async with _chat(tmp_path, **source) as chat:
        chat.switch("small")
        chat.restart()
        before = transcript_rows(chat.db, chat.sid)
        assert await chat.exhaust() and await chat.exhaust()
        assert transcript_rows(chat.db, chat.sid) == before


def _never_switched(chat):
    pass


def _answered_since(chat):
    chat.switch("small")
    chat.answered_by("small")


def _switched_back(chat):
    chat.switch("other")
    chat.switch("small")
    chat.switch("big")


def _same_model(chat):
    chat.switch("big")


def _by_a_bot(chat):
    chat.switch("small", SessionSource(**DM, is_bot=True))


def _new_chat_since(chat):
    chat.switch("small")
    chat.sid = chat.store.reset_session(chat.key).session_id


@pytest.mark.asyncio
@pytest.mark.parametrize(("arrange", "model"), [
    (_never_switched, "small"), (_answered_since, "small"), (_switched_back, "big"), (_same_model, "big"),
    (_by_a_bot, "small"), (_new_chat_since, "small"), (lambda chat: chat.switch("small"), "fallback"),
    (lambda chat: chat.switch("small"), None),
], ids=["never-switched", "answered-since", "switched-back", "same-model", "by-a-bot", "after-new", "fallback-model", "unknown-model"])
async def test_a_chat_too_big_for_any_other_reason_moves_to_a_fresh_session(tmp_path, arrange, model):
    async with _chat(tmp_path) as chat:
        arrange(chat)
        assert not await chat.exhaust(model)


@pytest.mark.asyncio
async def test_a_switch_counts_until_the_new_model_completes_a_turn(tmp_path):
    async with _chat(tmp_path) as chat:
        chat.switch("other")
        chat.switch("small")  # tried one after the other: "big" is still what answered last
        for unfinished in ({"failed": True, "final_response": "rate limited"}, {"interrupted": True, "final_response": "x"}, {}):
            note_answer(chat.runner, chat.key, "small", unfinished)
        note_answer(chat.runner, chat.key, "fallback", ANSWERED)
        assert await chat.exhaust()


@pytest.mark.asyncio
async def test_the_failed_message_of_a_kept_chat_is_closed_once(tmp_path):
    async with _chat(tmp_path) as chat:
        chat.switch("small")
        seed_messages(chat.db, chat.sid, {"role": "user", "content": "is it done?"})
        assert await chat.exhaust() and await chat.exhaust()  # a redelivery finds it closed
        rows = transcript_rows(chat.db, chat.sid)
        assert [r["role"] for r in rows] == ["user", "assistant", "user", "assistant"]
        assert "not processed" in rows[-1]["content"]


@pytest.mark.asyncio
async def test_a_kept_chat_pauses_its_loop_says_so_once_and_drops_the_queued_run(tmp_path):
    async with _chat(tmp_path) as chat:
        chat.switch("small")
        for sid in (chat.sid, "another-chat"):
            dispatch_loop_command(LoopManager(sid), "1m check CI --forever")
        mgr = LoopManager(chat.sid)
        assert mgr.fire_tick()
        queued = MessageEvent(text="wakeup", source=chat.source, internal=True,
                              message_id=json.dumps(["loop-tick", "r", mgr.state.queued_turn]))
        assert await loop_tick_is_current(chat.runner, queued, chat.sid)

        assert await chat.exhaust() and await chat.exhaust()  # a person's next message fails too

        state = LoopManager(chat.sid).state
        assert (state.status, state.prompt) == ("paused", "check CI")
        assert LoopManager("another-chat").is_active()
        assert not await loop_tick_is_current(chat.runner, queued, chat.sid)
        assert ["/loop resume" in reply for reply in chat.replies] == [True, False]

        dispatch_loop_command(LoopManager(chat.sid), "resume")
        assert LoopManager(chat.sid).is_active()


@pytest.mark.asyncio
async def test_a_paused_saved_heartbeat_does_nothing_and_stops_no_quiet_loop(tmp_path):
    async with _chat(tmp_path) as chat:
        chat.switch("small")
        HeartbeatManager(chat.sid).set("check CI", 600)

        def quiet(message_id="beat-1", metadata=None):
            event = MessageEvent(text="beat", source=chat.source, internal=True, message_id=message_id, metadata=metadata or {})
            event._heartbeat_session_id = chat.sid
            return event

        assert await resolve_heartbeat_owner(chat.runner, quiet(), chat.entry)
        assert await chat.exhaust()
        assert HeartbeatManager(chat.sid).state.status == "paused"
        assert not await resolve_heartbeat_owner(chat.runner, quiet(), chat.entry)
        assert await resolve_heartbeat_owner(chat.runner, quiet('["loop-tick","r","claim"]'), chat.entry)
        assert await resolve_heartbeat_owner(chat.runner, quiet(metadata={LOOP_TICK_METADATA: ""}), chat.entry)  # a slash command's run


@pytest.mark.asyncio
async def test_a_local_viewer_reads_the_pause_beside_the_error_card(tmp_path):
    """Desktop, the TUI and the CLI, also on a messaging chat's conversation that moved on: ``message.complete.warning``."""
    async with _chat(tmp_path) as chat:
        chat.switch("small")
        dispatch_loop_command(LoopManager(chat.sid), "1m check CI --forever")
        result = {"local_viewer": True}
        token = execution_result.set({"result": result})
        try:
            assert await chat.exhaust()
        finally:
            execution_result.reset(token)
        assert "/loop resume" in result["warning"] and chat.replies == ["Too long."]
