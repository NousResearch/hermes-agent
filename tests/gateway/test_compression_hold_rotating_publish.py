"""A turn released early must not strand its message on a rotating compression's parent.

A rotating compression (``compression.in_place=false``) reads its concurrent-tail ceiling in
``_publish_rotated_compaction`` before it flushes and clones the parent's rows into the child, so
a row appended to the parent after that read never reaches the live child. A fresh turn that
arrives while that publication is running must keep holding (its own per-turn budget) instead of
reusing wait credit an earlier turn spent behind the same holder.

Real pieces: an ``open_persistence`` state.db, ``AIAgent._compress_context`` with rotation (durable
lock, watermark, ``publish_compression_child`` tail clone), the gateway's
``_session_has_compression_in_flight`` and ``hold_for_inflight_compression``, and appends through a
second persistence handle. Controlled: the summarizer and the publication flush block on events,
and the hold reads a virtual clock that only its own poll sleeps advance, so no assertion depends
on wall-clock timing and the test never sleeps.
"""

import asyncio
import copy
import os
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import agent.conversation_compression as cc
import gateway.run_compression_hold as hold_mod
from agent.context_compressor import _DB_PERSISTED_MARKER
from gateway.run_busy import GatewayBusySessionMixin
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptView
from persistence.core.errors import CompressionClosed
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session

SID = "rotating-parent"
KEY = "agent:main:telegram:dm:555"
BUDGET = 1.0  # virtual seconds; four 0.25s polls spend it


class _Clock:
    """The hold's ``time``: advanced only by its poll sleeps while ``advancing``."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now


class _HoldAsyncio:
    """``asyncio`` as the hold sees it: real, except a poll sleep runs ``on_sleep`` instead."""

    def __init__(self, on_sleep):
        self._on_sleep = on_sleep

    def __getattr__(self, name):
        return getattr(asyncio, name)

    async def sleep(self, delay, result=None):
        await self._on_sleep(delay)
        await asyncio.sleep(0)
        return result


class _SessionStore:
    _lock = threading.Lock()

    def __init__(self):
        self._entries = {KEY: SimpleNamespace(session_id=SID)}

    def _ensure_loaded(self):
        return None


def _runner(store):
    class Runner(GatewayBusySessionMixin):
        persistence = store
        session_store = _SessionStore()

        def _is_session_run_current(self, key, generation):
            return True

        def _hygiene_turn_hold_budget(self):
            return BUDGET

    return Runner()


def _agent(store):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        return AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                       quiet_mode=True, persistence=store, session_id=SID, skip_context_files=True,
                       skip_memory=True)


def test_turn_arriving_during_rotating_publish_lands_in_live_child(tmp_path, monkeypatch):
    store = open_persistence(profile_scope(home=str(tmp_path / "hh")))
    writer = open_persistence(profile_scope(home=str(tmp_path / "hh")))  # the turns' own connection
    try:
        seed_session(store, SID, "telegram")
        seed_messages(store, SID, *[{"role": r, "content": f"h{i}"} for i, r in enumerate(["user", "assistant"] * 4)])
        summarizing, summarize, summarized = threading.Event(), threading.Event(), threading.Event()
        ceiling_read, publish = threading.Event(), threading.Event()

        def summary(messages, **_kw):
            summarizing.set()
            assert summarize.wait(30), "summarizer gate never opened"
            tail = [{k: v for k, v in copy.deepcopy(m).items() if k not in {_DB_PERSISTED_MARKER, "_row_id"}}
                    for m in messages[-2:]]
            summarized.set()
            return [{"role": "user", "content": "[CONTEXT COMPACTION] SUMMARY"}, *tail]

        agent = _agent(store)
        comp = MagicMock()
        comp.compress.side_effect = summary
        for name, value in dict(compression_count=1, last_prompt_tokens=0, last_completion_tokens=0,
                                _last_summary_error=None, _last_compress_aborted=False,
                                _last_aux_model_failure_model=None, _last_aux_model_failure_error=None).items():
            setattr(comp, name, value)
        agent.context_compressor = comp
        agent._compression_feasibility_checked = True
        agent.compression_in_place = False  # rotate
        loaded = conversation(store, SID)
        agent._persist_user_message_idx = len(loaded)

        # Publication window: the tail ceiling is read, then the parent flush waits for ``publish``.
        real_watermark, real_flush = cc._active_watermark, agent._flush_messages_to_session_db

        def watermark(*args, **kwargs):
            ceiling = real_watermark(*args, **kwargs)
            if summarized.is_set():  # the publish-time tail ceiling, not the lease-start watermark
                ceiling_read.set()
            return ceiling

        def flush(*args, **kwargs):
            if ceiling_read.is_set():
                assert publish.wait(30), "publication gate never opened"
            return real_flush(*args, **kwargs)

        monkeypatch.setattr(cc, "_active_watermark", watermark)
        agent._flush_messages_to_session_db = flush

        outcome = {}

        def compress():
            try:
                agent._compress_context(loaded, "sys", approx_tokens=120_000)
            except BaseException as exc:  # surfaced by the assertions below
                outcome["error"] = exc

        worker = threading.Thread(target=compress, daemon=True)
        clock = _Clock()
        phase = {"name": "first"}

        async def poll_sleep(delay):
            if phase["name"] == "first":
                clock.now += delay  # the first turn spends its budget behind the lock
            else:
                # The second turn is still holding: let the compression publish and finish.
                publish.set()
                await asyncio.to_thread(worker.join, 30)

        monkeypatch.setattr(hold_mod, "time", clock)
        monkeypatch.setattr(hold_mod, "asyncio", _HoldAsyncio(poll_sleep))

        def append(content):
            bound = store.lineage.tip(SID)  # what the admitted turn's agent is bound to
            try:
                writer.messages.append(bound, NewMessage.from_live({"role": "user", "content": content}))
            except CompressionClosed:
                writer.messages.append(writer.lineage.tip(bound), NewMessage.from_live({"role": "user", "content": content}))

        async def scenario():
            runner = _runner(store)
            worker.start()
            assert await asyncio.to_thread(summarizing.wait, 30), outcome  # lock held, summary pending
            assert store.coordination.get_compression_lock_holder(session_id=SID)
            # Turn 1 holds behind the summarizing attempt until its budget is spent, then writes
            # to the still-open parent (a concurrent tail row the rotation preserves).
            assert await hold_mod.hold_for_inflight_compression(runner, KEY, 1)
            append("first")
            summarize.set()
            assert await asyncio.to_thread(ceiling_read.wait, 30), outcome
            # Turn 2 arrives while the same attempt is publishing (ceiling already read).
            phase["name"] = "second"
            assert await hold_mod.hold_for_inflight_compression(runner, KEY, 1)
            append("second")
            publish.set()
            await asyncio.to_thread(worker.join, 30)

        asyncio.run(scenario())

        assert not worker.is_alive() and "error" not in outcome, outcome
        child = store.lineage.tip(SID)
        assert child != SID, "compression did not rotate"
        assert store.coordination.get_compression_lock_holder(session_id=SID) is None
        live = [m.get("content") for m in conversation(store, child)]
        parent = [m.get("content") for m in conversation(store, SID, ConversationRequest(view=TranscriptView.ALL))]
        assert "first" in live, live
        assert live.count("second") == 1, f"second message missing from live child {live}; parent rows {parent}"
    finally:
        writer.close()
        store.close()
