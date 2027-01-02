"""Zero-mock properties for the gateway's manual ``/compress`` (replaces ``tests/gateway/test_compress_command.py``).

Every example drives the shipped handler (``GatewayRunner._handle_compress_command`` /
``_run_manual_compression`` / ``_persist_manual_compression``) on the controls module's runner shell: a real
``SessionStore`` with its profile ``state.db``, the profile's real ``config.yaml`` (and, for the multiplexed
case, a real named profile home with its own ``config.yaml`` and ``.env``), a real temporary ``AIAgent`` built by
the runner, and the real compressor talking to the loopback model.

Properties:

* ``/compress`` commits in place whatever ``compression.enabled`` says: the session id is kept, every original
  row survives as a compaction-archived row (no destructive rewrite), and a durable summary-failure cooldown
  does not stop it (manual compression forces). A configured ``auxiliary.compression.model`` the provider
  answers with 404 is named in the reply with the error, even though the retry on the main model recovered, under
  either ``display.warning_notifications``. The temporary agent carries the chat's gateway session key and the
  configured ``agent.reasoning_effort``, and its teardown runs off the event loop (a heartbeat keeps ticking
  while ``close`` stalls).
* The context engine receives the FULL transcript (tool results and assistant ``tool_calls`` stubs) and is bound
  at construction to the chat's platform and gateway session key.
* A multiplexed gateway runs ``/compress`` under the source profile's scope: the summary call made in the
  executor thread uses the profile's named provider and its ``.env`` credential.
* Background triggers (``cache_expiry``, ``idle``) leave the route's ``updated_at`` alone and honour the cooldown;
  a manual run (no trigger) bumps it and forces.
* A rotated ``/compress`` keeps an atomically-published child (with its cloned foreign tail) as published, for
  the main and a multiplexed named profile; a commit after a ``/resume`` leaves the resumed route and its usage
  (as reopened from disk) and reports the child not adopted.
* On ``codex_app_server`` the live cached agent's thread is compacted with ``force`` (even with
  ``compression.codex_app_server_auto`` off/native) and the trigger reaches the durable-activity verdict.

Stand-ins, only at process/network boundaries:

* ``FakeLLMServer``: the loopback model HTTP endpoint (scripted 404 for the broken aux model).
* ``_CodexThread``: the Codex app-server RPC session (``compact_thread``) on the real codex agent; spawning the
  ``codex`` binary is the process boundary.
* A user context-engine plugin in ``$HERMES_HOME/plugins`` that logs what it is handed (real plugin discovery).
* ``_capture``: a call-through wrapper on ONE runner instance's ``_build_manual_compression_agent`` that records
  the real temporary agent it built, and a call-through wrapper on that one agent's ``close`` that records the
  thread, stalls 0.15 s (no real slow teardown exists to stand on) and then runs the real ``close``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import threading
import time
from pathlib import Path

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st

from agent import secret_scope
from agent.compaction.modes.manual import CompressRequest
from agent.transports.codex_app_server_session import TurnResult
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource, SessionStore
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import (
    NewMessage,
    RowVisibility,
    TranscriptRead,
    TranscriptView,
)
from tests.agent.compaction.test_gateway_compaction_controls_properties import (
    _SEQ,
    _env,
    _gateway,
    _home,
    _model_config,
    _seed_history,
    _write_config,
)
from tests.fakes.fake_llm_provider import Error, FakeLLMServer, Text
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_session

_BROKEN_AUX = "gemini-3-flash-preview"
_STALL = 0.15
_SLOW = dict(
    deadline=None,
    phases=[Phase.explicit, Phase.reuse, Phase.generate],
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
_COVERAGE: dict[str, int] = {}


@pytest.fixture(scope="module")
def llm():
    with FakeLLMServer() as srv:
        yield srv


def _aux(record):
    if record["body"].get("model") == _BROKEN_AUX:
        return Error(404, f"model not found: {_BROKEN_AUX}")
    return Text("Fake summary of the earlier conversation.")


def _capture(gw, beat: dict | None = None):
    """Call-through wrappers (see module docstring): the real temp agents built, and each close's thread/ticks."""
    built, closes = [], []
    real_build = gw.runner._build_manual_compression_agent

    async def build(*args, **kwargs):
        agent = await real_build(*args, **kwargs)
        real_close = agent.close

        def close(*a, **k):
            start = beat["n"] if beat else 0
            time.sleep(_STALL if beat else 0)  # health: allow HX013 -- a slow teardown the loop must not wait on
            closes.append((threading.get_ident(), (beat["n"] if beat else 0) - start))
            return real_close(*a, **k)

        agent.close = close
        built.append(agent)
        return agent

    gw.runner._build_manual_compression_agent = build
    return built, closes


def _with_heartbeat(make_coro):
    """Run *make_coro()* on a fresh loop beside a 5 ms heartbeat task; returns (loop thread, beat, result)."""
    beat = {"n": 0, "stop": False}

    async def main():
        async def heartbeat():
            while not beat["stop"]:
                beat["n"] += 1
                await asyncio.sleep(0.005)  # health: allow HX013 -- the heartbeat's tick interval

        task = asyncio.create_task(heartbeat())
        try:
            return threading.get_ident(), await make_coro(beat)
        finally:
            beat["stop"] = True
            await task

    loop_thread, result = asyncio.run(main())
    return loop_thread, beat, result


def _event(gw, text="/compress", source=None):
    return MessageEvent(
        text=text, source=source or gw.source, message_id=f"m{next(_SEQ)}"
    )


def _rows(store, session_id, view=TranscriptView.ALL):
    return store.messages.read_transcript(session_id, TranscriptRead(view=view))


def _archived(store, session_id) -> list:
    return [
        r
        for r in _rows(store, session_id)
        if r.visibility == RowVisibility.COMPACTION_ARCHIVED
    ]


def _assert_compacted_in_place(store, session_id, history) -> None:
    """Rows were archived, nothing was deleted: every original message is still stored, and fewer are active."""
    stored = [r.content for r in _rows(store, session_id)]
    assert _archived(store, session_id) and all(
        stored.count(c) >= 1 for c in (m["content"] for m in history)
    )
    assert len(_rows(store, session_id, TranscriptView.ACTIVE)) < len(history)


def _seed_cooldown(gw, session_id) -> None:
    gw.store.persistence.messages.record_compression_cooldown(
        session_id, time.time() + 600, "seeded failure"
    )


# --- /compress: in place, forced, aux failure surfaced, temp agent identity + off-loop teardown -----------------


@settings(max_examples=6, **_SLOW)
@given(
    auto=st.booleans(),
    warn=st.booleans(),
    aux_fails=st.booleans(),
    cooldown=st.booleans(),
    effort=st.sampled_from(["none", "high"]),
    exchanges=st.integers(5, 6),
)
@example(
    auto=False, warn=False, aux_fails=True, cooldown=True, effort="none", exchanges=5
)
@example(
    auto=True, warn=True, aux_fails=True, cooldown=False, effort="none", exchanges=6
)
@example(
    auto=False, warn=True, aux_fails=False, cooldown=False, effort="high", exchanges=5
)
def test_compress_commits_in_place_forced_naming_a_failed_aux_model(
    llm, auto, warn, aux_fails, cooldown, effort, exchanges
):
    llm.reset(aux=_aux)
    aux_cfg = (
        {"provider": "custom", "base_url": llm.base_url, "model": _BROKEN_AUX}
        if aux_fails
        else {}
    )
    _write_config(
        **_model_config(
            llm.base_url,
            compression={"enabled": auto, "in_place": True},
            agent={"api_max_retries": 1, "reasoning_effort": effort},
            display={"warning_notifications": warn},
            auxiliary={"title_generation": {"enabled": False}, "compression": aux_cfg},
        )
    )
    with _gateway() as gw:
        history = _seed_history(gw, exchanges)
        sid = gw.entry.session_id
        if cooldown:
            _seed_cooldown(gw, sid)

        async def run(beat):
            built, closes = _capture(gw, beat)
            return built, closes, await gw.runner._handle_compress_command(_event(gw))

        loop_thread, _beat, (built, closes, reply) = _with_heartbeat(run)

        assert reply.startswith("🗜️ Compressed") and "aborted" not in reply.lower(), (
            reply
        )
        # In place: same id, and the compacted rows survive archived (a destructive rewrite deletes them).
        assert gw.store.lookup_by_session_key(gw.key).session_id == sid
        _assert_compacted_in_place(gw.store.persistence, sid, history)
        models = [body.get("model") for body in llm.aux_requests()]
        if aux_fails:
            assert _BROKEN_AUX in reply and "404" in reply, reply
            assert models[0] == _BROKEN_AUX and models[-1] == "fake-model", models
        else:
            assert _BROKEN_AUX not in reply and models == ["fake-model"], models
        # The temporary agent: the chat's gateway session key and the configured reasoning effort.
        (agent,) = built
        assert agent._gateway_session_key == gw.key
        expected = (
            {"enabled": False}
            if effort == "none"
            else {"enabled": True, "effort": "high"}
        )
        assert agent.reasoning_config == expected
        # Teardown ran once, off the loop, and the loop kept beating while close stalled.
        ((close_thread, ticks),) = closes
        assert close_thread != loop_thread and ticks >= 5, (
            close_thread == loop_thread,
            ticks,
        )
        _COVERAGE[f"aux_fails={aux_fails}"] = (
            _COVERAGE.get(f"aux_fails={aux_fails}", 0) + 1
        )
        _COVERAGE[f"cooldown={cooldown}"] = _COVERAGE.get(f"cooldown={cooldown}", 0) + 1


def test_compress_property_reached_every_branch():
    """Runs after the property above (file order)."""
    for name in (
        "aux_fails=True",
        "aux_fails=False",
        "cooldown=True",
        "cooldown=False",
    ):
        assert _COVERAGE.get(name, 0) > 0, (name, _COVERAGE)


# --- the engine sees the full transcript and the chat's identity --------------------------------------------------

_ENGINE = """
import json, os
from agent.context_engine import ContextEngine


class RecordingEngine(ContextEngine):
    @property
    def name(self):
        return "recording_engine"

    def update_from_response(self, usage):
        pass

    def should_compress(self, prompt_tokens=None):
        return False

    def _log(self, row):
        with open(os.path.join(os.environ["HERMES_HOME"], "recording_engine.jsonl"), "a") as log:
            log.write(json.dumps(row) + "\\n")

    def on_session_start(self, session_id, **kwargs):
        self._log({"event": "start", "platform": kwargs.get("platform"),
                   "conversation_id": kwargs.get("conversation_id"), "boundary": kwargs.get("boundary_reason")})

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        self._log({"event": "compress", "roles": [m.get("role") for m in messages],
                   "calls": [c["id"] for m in messages for c in (m.get("tool_calls") or [])],
                   "results": [m.get("tool_call_id") for m in messages if m.get("role") == "tool"]})
        return [messages[0], {"role": "assistant", "content": "ENGINE_SUMMARY"}, *messages[-1:]]


def register(ctx):
    ctx.register_context_engine(RecordingEngine())
"""


@settings(max_examples=3, **_SLOW)
@given(exchanges=st.integers(3, 5))
def test_compress_hands_the_engine_the_full_transcript_and_the_chats_identity(
    llm, exchanges
):
    plugin = _home() / "plugins" / "recording_engine"
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "__init__.py").write_text(_ENGINE, encoding="utf-8")
    log = _home() / "recording_engine.jsonl"
    log.unlink(missing_ok=True)
    llm.reset()
    _write_config(
        **_model_config(
            llm.base_url,
            compression={"enabled": False, "in_place": True},
            context={"engine": "recording_engine"},
            auxiliary={"title_generation": {"enabled": False}},
        )
    )
    with _gateway() as gw:
        history = _seed_history(gw, exchanges)
        reply = asyncio.run(gw.runner._handle_compress_command(_event(gw)))
        assert reply.startswith("🗜️ Compressed"), reply
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        starts = [r for r in rows if r["event"] == "start" and r["boundary"] is None]
        assert starts and all(
            r["platform"] == "telegram" and r["conversation_id"] == gw.key
            for r in starts
        ), rows
        (seen,) = [r for r in rows if r["event"] == "compress"]
        assert seen["roles"] == [m["role"] for m in history]
        ids = [m["tool_call_id"] for m in history if m["role"] == "tool"]
        assert seen["calls"] == ids and seen["results"] == ids


# --- multiplexed: the source profile's scope reaches the executor-thread summary call ---------------------------


@settings(max_examples=2, **_SLOW)
@given(profile=st.sampled_from(["milo", "fitness"]))
def test_multiplexed_compress_runs_under_the_source_profiles_secret_scope(llm, profile):
    llm.reset()
    credential = f"{profile}-scoped-credential-{next(_SEQ)}"
    home = _home() / "profiles" / profile
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        json.dumps(
            _model_config(
                llm.base_url,
                compression={"in_place": True},
                providers={
                    "scoped-llm": {
                        "name": "scoped-llm",
                        "base_url": llm.base_url,
                        "key_env": "SCOPED_KEY",
                    }
                },
                auxiliary={
                    "title_generation": {"enabled": False},
                    "compression": {
                        "provider": "scoped-llm",
                        "model": f"{profile}-summary",
                    },
                },
            )
        ),
        encoding="utf-8",
    )
    (home / ".env").write_text(f"SCOPED_KEY={credential}\n", encoding="utf-8")
    _write_config(
        **_model_config(
            llm.base_url, auxiliary={"title_generation": {"enabled": False}}
        )
    )
    with _gateway() as gw:
        gw.config.multiplex_profiles = True
        source = SessionSource(
            platform=Platform.TELEGRAM,
            chat_id=f"chat-{next(_SEQ)}",
            chat_type="dm",
            user_id="7001",
            profile=profile,
        )
        secret_scope.set_multiplex_active(True)
        try:
            entry = gw.store.get_or_create_session(source)
            assert entry.session_key.startswith(f"agent:{profile}:")
            for i in range(16):
                gw.store.append_to_transcript(
                    entry.session_id,
                    {
                        "role": ("user", "assistant")[i % 2],
                        "content": f"turn {i} " + "lorem " * 300,
                    },
                )
            reply = asyncio.run(
                gw.runner._handle_compress_command(_event(gw, source=source))
            )
        finally:
            secret_scope.set_multiplex_active(False)
        assert reply.startswith("🗜️ Compressed") and "failed" not in reply.lower(), reply
        aux = [r for r in llm.requests if r["kind"] == "aux"]
        assert [(r["body"]["model"], r["auth"]) for r in aux] == [
            (f"{profile}-summary", f"Bearer {credential}")
        ]


# --- background triggers: no route-clock bump, cooldown honoured ------------------------------------------------


@settings(max_examples=6, **_SLOW)
@given(trigger=st.sampled_from([None, "cache_expiry", "idle"]), cooldown=st.booleans())
@example(trigger="cache_expiry", cooldown=False)
@example(trigger="idle", cooldown=False)
@example(trigger=None, cooldown=True)
def test_background_compaction_leaves_the_route_clock_alone(llm, trigger, cooldown):
    llm.reset()
    _write_config(
        **_model_config(
            llm.base_url,
            compression={"in_place": True},
            auxiliary={"title_generation": {"enabled": False}},
        )
    )
    with _gateway() as gw:
        history = _seed_history(gw, 5)
        sid = gw.entry.session_id
        if cooldown:
            _seed_cooldown(gw, sid)
        before = gw.store.lookup_by_session_key(gw.key).updated_at
        time.sleep(0.01)  # health: allow HX013 -- a bump would move updated_at past its clock resolution
        asyncio.run(
            gw.runner._run_manual_compression(
                gw.source,
                gw.entry,
                gw.store.load_transcript(sid),
                CompressRequest(),
                trigger=trigger,
            )
        )
        after = gw.store.lookup_by_session_key(gw.key).updated_at
        compacted = bool(_archived(gw.store.persistence, sid))
        assert compacted is (trigger is None or not cooldown), (trigger, cooldown)
        if compacted:
            _assert_compacted_in_place(gw.store.persistence, sid, history)
        assert (after > before) is (compacted and trigger is None), (before, after)


# --- rotated commits: a published child is kept; a /resume keeps its route ------------------------------------


def _publish_child(db, parent: str, foreign: int) -> tuple[str, list[dict]]:
    """Publish *parent*'s compression child the way a rotating compaction does: the handoff plus the foreign
    turns that landed after the watermark, cloned in one transaction."""
    db.messages.append(
        parent, NewMessage.from_live({"role": "assistant", "content": "old turn"})
    )
    watermark = db.messages.active_watermark(parent).last_active
    for i in range(foreign):
        db.messages.append(
            parent,
            NewMessage.from_live({"role": "assistant", "content": f"foreign turn {i}"}),
        )
    ceiling = db.messages.active_watermark(parent).last_active
    child, handoff = (
        f"child-{next(_SEQ)}",
        [{"role": "assistant", "content": "compressed summary"}],
    )
    db.lineage.publish_compression_child(
        parent,
        CompressionChild(session_id=child, source="telegram"),
        [NewMessage.from_live(m) for m in handoff],
        watermark=watermark,
        watermark_ceiling=ceiling,
        require_compression_lease=False,
    )
    return child, handoff


def _child_agent(llm, child: str):
    from run_agent import AIAgent

    return AIAgent(
        base_url=llm.base_url,
        api_key="sk-fake",
        provider="custom",
        model="fake-model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        enabled_toolsets=["todo"],
        session_id=child,
        persistence=None,
    )


@settings(max_examples=4, **_SLOW)
@given(profile=st.sampled_from(["main", "fitness"]), foreign=st.integers(1, 3))
@example(profile="fitness", foreign=1)
@example(profile="main", foreign=2)
def test_rotated_compress_keeps_the_atomically_published_foreign_tail(
    llm, profile, foreign
):
    (_home() / "profiles" / "fitness").mkdir(parents=True, exist_ok=True)
    (_home() / "profiles" / "fitness" / "config.yaml").write_text(
        "{}\n", encoding="utf-8"
    )
    _write_config(**_model_config(llm.base_url))
    with _gateway() as gw:
        gw.config.multiplex_profiles = True
        source = SessionSource(
            platform=Platform.TELEGRAM,
            chat_id=f"chat-{next(_SEQ)}",
            chat_type="dm",
            user_id="7001",
            profile=None if profile == "main" else profile,
        )
        entry = gw.store.get_or_create_session(source)
        assert entry.session_key.startswith(f"agent:{profile}:")
        db = gw.store._persistence_for_key(entry.session_key)
        child, handoff = _publish_child(db, entry.session_id, foreign)
        adopted = asyncio.run(
            gw.runner._persist_manual_compression(
                _child_agent(llm, child), entry, source, handoff
            )
        )
        assert adopted is True and entry.session_id == child
        assert gw.store.lookup_by_session_key(entry.session_key).session_id == child
        assert [m["content"] for m in transcript_rows(db, child)] == [
            "compressed summary",
            *(f"foreign turn {i}" for i in range(foreign)),
        ]


@settings(max_examples=3, **_SLOW)
@given(tokens=st.integers(1, 2_000_000))
@example(tokens=43_210)
def test_compaction_commit_after_a_resume_leaves_the_resumed_route_and_usage(
    llm, tokens
):
    _write_config(**_model_config(llm.base_url))
    with _gateway() as gw:
        db, key = gw.store.persistence, gw.key
        compacting = dataclasses.replace(gw.entry)
        child, handoff = _publish_child(db, compacting.session_id, 1)
        newer = seed_session(db, f"newer-{next(_SEQ)}", "telegram")
        assert (
            gw.store.switch_session(key, newer) is not None
        )  # the /resume that took the key mid-summary
        gw.store.update_session(key, last_prompt_tokens=tokens)
        adopted = asyncio.run(
            gw.runner._persist_manual_compression(
                _child_agent(llm, child), compacting, gw.source, handoff
            )
        )
        assert adopted is False
        sessions_dir = gw.store.sessions_dir
    reopened = SessionStore(sessions_dir=Path(sessions_dir), config=gw.config)
    try:
        entry = reopened.lookup_by_session_key(key)
        assert (entry.session_id, entry.last_prompt_tokens) == (newer, tokens)
    finally:
        reopened.close_all_db_handles()


# --- codex_app_server: the live thread is compacted, forced, trigger forwarded ------------------------------


class _CodexThread:
    """The Codex app-server RPC session stand-in (process boundary): counts ``thread/compact`` requests."""

    def __init__(self) -> None:
        self.compact_calls = 0

    def compact_thread(self):
        self.compact_calls += 1
        return TurnResult(
            thread_id="thread-1",
            turn_id=f"compact-{self.compact_calls}",
            compacted=True,
        )

    def close(self) -> None:
        pass


@settings(max_examples=6, **_SLOW)
@given(
    trigger=st.sampled_from([None, "cache_expiry"]),
    auto=st.sampled_from(["off", "native", "hermes"]),
)
@example(trigger="cache_expiry", auto="off")
@example(trigger=None, auto="native")
def test_codex_compress_compacts_the_live_thread_forced_with_its_trigger(
    llm, trigger, auto
):
    from run_agent import AIAgent

    llm.reset()
    cfg = _model_config(
        llm.base_url,
        compression={"codex_app_server_auto": auto},
        auxiliary={"title_generation": {"enabled": False}},
    )
    cfg["model"] = {
        "provider": "openai",
        "openai_runtime": "codex_app_server",
        "default": "gpt-5.4",
    }
    _write_config(**cfg)
    with _env(OPENAI_API_KEY="sk-fake"), _gateway() as gw:
        model, runtime = gw.runner._resolve_session_agent_runtime(
            source=gw.source, session_key=gw.key
        )
        agent = AIAgent(
            **runtime,
            model=model,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            session_id=gw.entry.session_id,
            persistence=gw.store.persistence,
        )
        assert agent.api_mode == "codex_app_server"
        agent._codex_session = thread = _CodexThread()
        gw.runner._agent_cache[gw.key] = (agent, "signature")
        history = _seed_history(gw, 3)
        reply = asyncio.run(
            gw.runner._run_manual_compression(
                gw.source, gw.entry, history, CompressRequest(), trigger=trigger
            )
        )
        assert "compacted" in reply and thread.compact_calls == 1, reply
        assert (
            gw.runner._cached_agent_for(gw.key, lockless_fallback=True) is agent
        )  # the thread owner stays
        record = gw.store.persistence.sessions.get(gw.entry.session_id)
        assert (record.last_activity_provenance == "agent.compression") is (
            trigger is None
        ), record
        assert llm.requests == []
