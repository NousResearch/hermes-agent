"""Zero-mock properties: codex app-server compaction from the gateway, and the session split a failed turn syncs.

Replaces ``tests/gateway/test_codex_hygiene_compaction.py`` and ``tests/gateway/test_compression_failure_session_sync.py``.

Real objects throughout: a ``GatewayRunner`` shell (the constructor's own init steps) over a real ``SessionStore`` and
its profile ``state.db``; real ``AIAgent`` objects built with ``api_mode="codex_app_server"`` whose
``codex_app_server_auto`` mode comes from the profile's ``config.yaml``; the real hygiene entry
(``run_codex_hygiene_compaction``), the real manual entry (``GatewayRunner._compress_codex_app_server_session``), the
real ``AIAgent._compress_context`` codex route, the real read-file tool (``read_file_tool``) whose dedup stub shows
whether a compaction released a session's reads, and the real ``GatewayRunner._run_agent`` turn.

Stand-ins, only at process/network boundaries:

* ``_CodexThread``: the Codex app-server RPC client (``compact_thread``/``close``), set as the agent's
  ``_codex_session``. It answers like the app-server (a compacted ``TurnResult``, an error result, or a stall past the
  host timeout) and records the ContextVar value and thread each call ran with.
* ``FakeLLMServer``: the loopback model, so a failed turn gets a real 400/429 from the wire, and a local
  summarizer (which must never run on this runtime) would show up as an auxiliary request.

The failed-turn split is reached the real way: ``state.db`` holds the routed session ended by compression with a live
continuation (a session an older build rotated); the real agent adopts the continuation at turn start, then the
model call fails.
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import copy
import itertools
import threading
import time
from pathlib import Path

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st

from agent.i18n import t
from agent.transports.codex_app_server_session import TurnResult
from gateway.config import Platform
from gateway.run import _AGENT_PENDING_SENTINEL, run_codex_hygiene_compaction
from gateway.session import SessionSource, SessionStore
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import SessionId
from tests.agent.compaction.test_gateway_compaction_controls_properties import (
    _env,
    _gateway,
    _home,
    _model_config,
    _write_config,
)
from tests.fakes.fake_llm_provider import Error, FakeLLMServer

_SEQ = itertools.count()
_SCOPE = contextvars.ContextVar("r3_codex_scope", default=None)
_SLOW = settings(
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
    phases=[Phase.explicit, Phase.reuse, Phase.generate],
)


@pytest.fixture(scope="module")
def llm():
    with FakeLLMServer() as srv:
        yield srv


class _CodexThread:
    """The Codex app-server RPC client: records each call's ContextVar value and thread."""

    def __init__(self, answer: str = "ok", stall: float = 0.0) -> None:
        self.answer, self.stall = answer, stall
        self.calls: list[tuple[object, int]] = []
        self.closed = False

    def compact_thread(self) -> TurnResult:
        self.calls.append((_SCOPE.get(), threading.get_ident()))
        if self.stall:
            time.sleep(self.stall)  # health: allow HX013 -- an app-server that answers after the host timeout
        if self.answer == "error":
            return TurnResult(
                thread_id="thread-1",
                turn_id=f"compact-{len(self.calls)}",
                error="compaction failed",
            )
        return TurnResult(
            thread_id="thread-1", turn_id=f"compact-{len(self.calls)}", compacted=True
        )

    def close(self) -> None:
        self.closed = True


def _codex_agent(gw, llm, agent_mode: str, thread: _CodexThread | None):
    """A real AIAgent on the codex app-server runtime; its auto mode is the profile's config.yaml value."""
    from run_agent import AIAgent

    _write_config(
        **_model_config(
            llm.base_url,
            compression={"codex_app_server_auto": agent_mode},
            auxiliary={"title_generation": {"enabled": False}},
        )
    )
    agent = AIAgent(
        base_url=llm.base_url,
        api_key="sk-fake",
        provider="custom",
        model="fake-model",
        api_mode="codex_app_server",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        enabled_toolsets=["todo"],
        session_id=gw.entry.session_id,
        persistence=gw.store.persistence,
        platform="telegram",
    )
    assert agent.api_mode == "codex_app_server"
    agent._codex_session = thread
    agent._cached_system_prompt = f"cached prompt {next(_SEQ)}"
    return agent


def _history(n: int) -> list[dict]:
    return [
        {"role": ("user", "assistant")[i % 2], "content": f"m{i} " * 40}
        for i in range(n)
    ]


class _Reads:
    """One file read through the real read_file tool under the live session id and under ``default``."""

    def __init__(self, sid: str) -> None:
        from tools.builtin.files.tool import read_file_tool

        self._read, self.sid = read_file_tool, sid
        self.path = _home() / f"live-{next(_SEQ)}.txt"
        self.path.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
        for task in (sid, "default"):
            self._read(str(self.path), task_id=task)

    def stubbed(self, task: str) -> bool:
        """Whether a re-read is the dedup stub (ask once per task: a repeated stub is answered in full)."""
        return '"status": "unchanged"' in self._read(str(self.path), task_id=task)


def _count(agent) -> int:
    return agent.context_compressor.compression_count


def _streak_after_increment(gw) -> int:
    return gw.coordination.increment_hygiene_failure_streak(session_key=gw.key)


# --- hygiene (automatic) entry -----------------------------------------------------------------

_MODES = st.sampled_from(["hermes", "native", "off", "HERMES", "banana", ""])


def _hygiene_expectation(
    mode, cache, thread, agent_mode, awaiting, hard_limit, answer
) -> str:
    norm = (mode or "native").lower()
    norm = norm if norm in {"native", "hermes", "off"} else "native"
    if norm != "hermes":
        return f"skipped:mode={norm}"
    if cache != "agent":
        return "skipped:no-cached-agent"
    if not thread:
        return "skipped:no-live-thread"
    if awaiting and not hard_limit:
        return "skipped:awaiting-usage"
    if agent_mode != "hermes" or answer == "error":
        return "failed:no-boundary"  # the live agent's own route skipped (its mode) or the app-server failed
    return "compacted"


_COVERAGE: dict[str, int] = {}


@settings(_SLOW, max_examples=20)
@given(
    mode=_MODES,
    cache=st.sampled_from(["agent", "agent", "none", "pending"]),
    thread=st.booleans(),
    agent_mode=st.sampled_from(["hermes", "hermes", "native", "off"]),
    awaiting=st.booleans(),
    hard_limit=st.booleans(),
    answer=st.sampled_from(["ok", "ok", "error"]),
    streak=st.integers(0, 3),
    scope=st.text("abcxyz", min_size=1, max_size=6),
    size=st.integers(2, 40),
)
@example(
    mode="hermes",
    cache="agent",
    thread=True,
    agent_mode="hermes",
    awaiting=False,
    hard_limit=False,
    answer="ok",
    streak=1,
    scope="profile",
    size=30,
)
@example(
    mode="hermes",
    cache="none",
    thread=True,
    agent_mode="hermes",
    awaiting=False,
    hard_limit=False,
    answer="ok",
    streak=0,
    scope="p",
    size=30,
)
@example(
    mode="native",
    cache="agent",
    thread=True,
    agent_mode="hermes",
    awaiting=False,
    hard_limit=False,
    answer="ok",
    streak=0,
    scope="p",
    size=30,
)
@example(
    mode="off",
    cache="agent",
    thread=True,
    agent_mode="hermes",
    awaiting=False,
    hard_limit=False,
    answer="ok",
    streak=0,
    scope="p",
    size=30,
)
@example(
    mode="banana",
    cache="agent",
    thread=True,
    agent_mode="hermes",
    awaiting=False,
    hard_limit=False,
    answer="ok",
    streak=0,
    scope="p",
    size=30,
)
@example(
    mode="hermes",
    cache="agent",
    thread=True,
    agent_mode="hermes",
    awaiting=True,
    hard_limit=False,
    answer="ok",
    streak=0,
    scope="p",
    size=30,
)
@example(
    mode="hermes",
    cache="agent",
    thread=True,
    agent_mode="hermes",
    awaiting=True,
    hard_limit=True,
    answer="ok",
    streak=2,
    scope="p",
    size=30,
)
@example(
    mode="hermes",
    cache="agent",
    thread=True,
    agent_mode="native",
    awaiting=False,
    hard_limit=False,
    answer="ok",
    streak=1,
    scope="p",
    size=30,
)
@example(
    mode="hermes",
    cache="agent",
    thread=True,
    agent_mode="hermes",
    awaiting=False,
    hard_limit=True,
    answer="error",
    streak=1,
    scope="p",
    size=30,
)
@example(
    mode="hermes",
    cache="agent",
    thread=False,
    agent_mode="hermes",
    awaiting=False,
    hard_limit=False,
    answer="ok",
    streak=0,
    scope="p",
    size=30,
)
def test_hygiene_compacts_only_the_live_thread_in_hermes_mode(
    llm,
    mode,
    cache,
    thread,
    agent_mode,
    awaiting,
    hard_limit,
    answer,
    streak,
    scope,
    size,
):
    """``run_codex_hygiene_compaction``: only ``hermes`` (unknown modes read as ``native``) with a cached live agent
    owning a thread compacts, through that thread's ``compact_thread`` on a worker thread that carries the caller's
    ContextVars; a pending usage verdict defers unless the hard limit is reached. A compaction records one boundary,
    resets the persisted hygiene failure streak and releases the read dedup of the live session id (never
    ``default``). Every path keeps the live agent cached and never rewrites the transcript mirror."""
    llm.reset()
    with _gateway() as gw:
        rpc = _CodexThread(answer) if thread else None
        agent = _codex_agent(gw, llm, agent_mode, rpc)
        if awaiting:
            agent.context_compressor.awaiting_real_usage_after_compression = True
        entry = {"agent": (agent, 0.0), "pending": _AGENT_PENDING_SENTINEL}.get(cache)
        if entry is not None:
            gw.runner._agent_cache[gw.key] = entry
        for _ in range(streak):
            gw.coordination.increment_hygiene_failure_streak(session_key=gw.key)
        reads = _Reads(agent.session_id)
        history = _history(size)
        before = copy.deepcopy(history)

        async def hygiene():
            token = _SCOPE.set(scope)
            try:
                return threading.get_ident(), await run_codex_hygiene_compaction(
                    gw.runner,
                    gw.key,
                    agent.session_id,
                    auto_mode=mode,
                    history=history,
                    approx_tokens=345_000,
                    timeout_seconds=30.0,
                    hard_limit_reached=hard_limit,
                )
            finally:
                _SCOPE.reset(token)

        loop_thread, outcome = asyncio.run(hygiene())
        expected = _hygiene_expectation(
            mode, cache, thread, agent_mode, awaiting, hard_limit, answer
        )
        _COVERAGE[expected.split("=")[0]] = 1
        assert outcome == expected
        compacted = outcome == "compacted"
        reached_thread = (
            expected in ("compacted", "failed:no-boundary") and agent_mode == "hermes"
        )
        assert len(rpc.calls if rpc else []) == int(reached_thread)
        for value, worker in rpc.calls if rpc else []:
            assert value == scope, "the worker lost the caller's ContextVars"
            assert worker != loop_thread, "compaction must run off the event loop"
        assert _count(agent) == int(compacted)
        assert history == before, "the transcript mirror is never rewritten"
        assert _streak_after_increment(gw) == (1 if compacted else streak + 1)
        assert reads.stubbed(agent.session_id) is not compacted
        assert reads.stubbed("default"), "only the live session's reads are released"
        if cache == "agent":
            assert gw.runner._agent_cache[gw.key][0] is agent, (
                "hygiene never evicts the thread owner"
            )
        assert llm.aux_requests() == [], "no local summarizer on this runtime"


def test_hygiene_property_reached_every_outcome():
    """Runs after the property above (file order)."""
    assert set(_COVERAGE) >= {
        "compacted",
        "skipped:mode",
        "skipped:no-cached-agent",
        "skipped:no-live-thread",
        "skipped:awaiting-usage",
        "failed:no-boundary",
    }, _COVERAGE


@settings(_SLOW, max_examples=2)
@given(cooldown=st.floats(60, 900))
def test_hygiene_timeout_records_a_persistent_cooldown_and_keeps_the_agent(
    llm, cooldown
):
    """A compaction that outlives the host timeout returns ``failed:timeout``, persists a compression cooldown on
    the session row in ``state.db`` and keeps the live agent cached (its thread holds the only real context)."""
    llm.reset()
    with _gateway() as gw:
        agent = _codex_agent(gw, llm, "hermes", _CodexThread(stall=1.6))
        gw.runner._agent_cache[gw.key] = (agent, 0.0)
        gw.coordination.increment_hygiene_failure_streak(session_key=gw.key)
        started = time.time()
        outcome = asyncio.run(
            run_codex_hygiene_compaction(
                gw.runner,
                gw.key,
                agent.session_id,
                auto_mode="hermes",
                history=_history(10),
                approx_tokens=345_000,
                timeout_seconds=1.0,
                failure_cooldown_seconds=cooldown,
            )
        )
        assert outcome == "failed:timeout"
        state = gw.store.persistence.messages.read_compression_cooldown(
            agent.session_id, time.time()
        )
        assert state is not None
        assert started + cooldown - 5 <= state.until <= time.time() + cooldown + 5
        assert gw.runner._agent_cache[gw.key][0] is agent
        assert _streak_after_increment(gw) == 2, (
            "a failed hygiene pass keeps the streak"
        )


# --- manual (forced) entry ---------------------------------------------------------------------


@settings(_SLOW, max_examples=16)
@given(
    entry=st.sampled_from(["slash", "force"]),
    cached=st.booleans(),
    thread=st.booleans(),
    agent_mode=st.sampled_from(["hermes", "native", "off"]),
    awaiting=st.booleans(),
    size=st.integers(2, 40),
)
@example(
    entry="slash", cached=True, thread=True, agent_mode="off", awaiting=False, size=10
)
@example(
    entry="slash", cached=True, thread=True, agent_mode="hermes", awaiting=True, size=10
)
@example(
    entry="force",
    cached=True,
    thread=True,
    agent_mode="native",
    awaiting=False,
    size=30,
)
@example(
    entry="force", cached=True, thread=False, agent_mode="off", awaiting=False, size=30
)
@example(
    entry="slash",
    cached=False,
    thread=True,
    agent_mode="hermes",
    awaiting=False,
    size=10,
)
def test_manual_compress_compacts_the_live_thread_in_every_mode(
    llm, entry, cached, thread, agent_mode, awaiting, size
):
    """Manual ``/compress`` on this runtime is the user's decision: in every auto mode (and past a pending usage
    verdict) it compacts the live agent's thread, keeps that agent cached and releases the live session's read
    dedup. ``force=True`` never rewrites the mirror and returns the cached prompt; without a live thread nothing
    runs, and the local transcript compressor never does."""
    llm.reset()
    with _gateway() as gw:
        rpc = _CodexThread() if thread else None
        agent = _codex_agent(gw, llm, agent_mode, rpc)
        if awaiting:
            agent.context_compressor.awaiting_real_usage_after_compression = True
        if cached:
            gw.runner._agent_cache[gw.key] = (agent, 0.0)
        reads = _Reads(agent.session_id)
        live = thread and (cached or entry == "force")
        if entry == "slash":
            reply = asyncio.run(
                gw.runner._compress_codex_app_server_session(gw.key, agent.session_id)
            )
            assert reply == t(
                "gateway.compress.codex_compacted"
                if live
                else "gateway.compress.codex_nothing"
            )
        else:
            messages = _history(size)
            before = copy.deepcopy(messages)
            returned, prompt = agent._compress_context(
                messages,
                "system",
                approx_tokens=345_000,
                force=True,
                task_id=agent.session_id,
            )
            assert returned is messages and returned == before
            assert prompt == agent._cached_system_prompt
        assert reads.stubbed(agent.session_id) is not live
        assert len(rpc.calls if rpc else []) == int(live)
        assert _count(agent) == int(live)
        assert reads.stubbed("default")
        if cached:
            assert gw.runner._agent_cache[gw.key][0] is agent
        assert llm.aux_requests() == [], (
            "the local transcript compressor never runs on this runtime"
        )


# --- a failed turn still syncs the compression split -------------------------------------------


def _rotate_like_an_older_build(gw_store, parent: str, child: str) -> None:
    gw_store.lineage.publish_compression_child(
        parent,
        CompressionChild(
            session_id=SessionId(child), source="telegram", model="fake-model"
        ),
        [
            NewMessage(
                "user", "[CONTEXT COMPACTION] summary of the earlier conversation"
            )
        ],
        require_compression_lease=False,
    )


@settings(_SLOW, max_examples=8)
@given(
    rotated=st.booleans(),
    status=st.sampled_from([400, 429]),
    topic=st.booleans(),
    turns=st.integers(1, 3),
)
@example(rotated=True, status=400, topic=True, turns=1)
@example(rotated=True, status=429, topic=False, turns=1)
@example(rotated=False, status=429, topic=True, turns=2)
def test_failed_turn_still_syncs_the_compression_split(
    llm, rotated, status, topic, turns
):
    """``GatewayRunner._run_agent``: when the agent moved to a compression continuation and the model call then
    failed, the failure result names the continuation with ``history_offset`` 0, the session store adopts it
    durably (a reloaded store routes to it), its gateway peer is recorded, and a Telegram topic lane's binding
    follows it. Without a split nothing moves. The structured failure (``failure_reason``, ``completed``) survives."""
    llm.reset(
        script=lambda _r: Error(status, "scripted provider failure", retry_after=0)
    )
    _write_config(
        **_model_config(
            llm.base_url, auxiliary={"title_generation": {"enabled": False}}
        )
    )
    with (
        _env(TELEGRAM_ALLOWED_USERS="7001", HERMES_TOOL_PROGRESS_MODE="off"),
        _gateway() as gw,
    ):
        store = gw.store.persistence
        source = SessionSource(
            platform=Platform.TELEGRAM,
            chat_id=f"tc-{next(_SEQ)}",
            chat_type="dm",
            user_id="7001",
            thread_id="77" if topic else None,
        )
        if topic:
            store.routing.enable_topic_mode(chat_id=source.chat_id, user_id="7001")
        entry = gw.store.get_or_create_session(source)
        parent, child = entry.session_id, f"child-{next(_SEQ)}"
        if rotated:
            _rotate_like_an_older_build(store, parent, child)
        # The chat's name became known after the session was created: only a peer record writes it to a row.
        source = dataclasses.replace(source, chat_name=f"Chat {next(_SEQ)}")
        history = _history(2 * turns)
        result = asyncio.run(
            asyncio.wait_for(
                gw.runner._run_agent(
                    message="continue",
                    context_prompt="",
                    history=history,
                    source=source,
                    session_id=parent,
                    session_key=entry.session_key,
                ),
                60,
            )
        )

        assert result["failed"] is True and result["completed"] is False
        assert (
            result["failure_reason"] == {400: "format_error", 429: "rate_limit"}[status]
        )
        now = child if rotated else parent
        assert result["session_id"] == now
        assert (result["history_offset"] == 0) is rotated
        assert gw.store._entries[entry.session_key].session_id == now
        reloaded = SessionStore(
            sessions_dir=Path(gw.store.sessions_dir), config=gw.config
        )
        try:
            assert reloaded.peek_session_id(entry.session_key) == now, (
                "the adoption is durable"
            )
        finally:
            reloaded.close_all_db_handles()
        row = store.sessions.get(now)
        assert (row.session_key, row.chat_id, row.user_id) == (
            entry.session_key,
            source.chat_id,
            "7001",
        )
        if rotated:
            assert row.display_name == source.chat_name, (
                "the continuation's gateway peer is recorded"
            )
        binding = (
            store.routing.get_topic_binding_for_session(session_id=child)
            if rotated
            else None
        )
        if rotated:
            assert (binding is not None) is topic
            if topic:
                assert (binding.session_key, str(binding.thread_id)) == (
                    entry.session_key,
                    "77",
                )
