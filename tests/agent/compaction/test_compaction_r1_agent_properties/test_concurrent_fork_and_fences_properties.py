"""Zero-mock properties: per-session compression lock, heartbeat, in-place commit, cancellation fences, cooldown
rollback, review-fork detachment, stall-retry fence publication and the resumed child's effect-fence owner.

Replaces ``tests/agent/test_compression_concurrent_fork.py``, ``tests/agent/test_compression_commit_fence_race.py``
and ``tests/agent/subagents/test_resume_fence_owner_after_compression.py``.

Every example drives shipped code: a real ``AIAgent`` routed to a loopback ``FakeLLMServer``, a private real SQLite
store opened per example inside its own ``TemporaryDirectory``, real threads ordered by ``threading.Event``s, and real
store failures (TEMP triggers on the store's own writer connection). Observations come from real sinks: the store's
rows, the writer connection's ``set_trace_callback`` (statement text), the agent's ``status_callback`` and its own
activity labels.

Stand-ins, each at a plugin, process or input boundary:

* ``_Engine`` is a ``ContextCompressor`` subclass bound with ``agent.context_compressor = engine`` (the context-engine
  plugin boundary). It overrides only ``compress`` (a scripted engine outcome, or the real one when unscripted) and
  ``_call_summary_llm`` (the summary-model call). ``_StrictEngine`` narrows ``compress`` to an old plugin signature,
  ``_BombEngine`` publishes a ``compress`` whose ``__signature__`` raises, ``_PluginEngine`` is a bare
  ``ContextEngine`` (a third-party engine) recording ``on_session_start``. A user plugin engine written into the test's
  ``HERMES_HOME`` whose detaching ``bind_session_state`` raises stands in for a third-party engine that cannot detach.
* ``agent._compression_activity_heartbeat_interval`` / ``_compression_lock_refresh_interval`` are the host's interval
  knobs (declared host defaults), set to sub-second values so a tick is reachable.
* ``touch_raises`` replaces ``_touch_activity`` on the one agent instance with a raising callable: the real method never
  raises, and the heartbeat's tolerance of a raising sink is the behaviour under test.
* ``_CommitBarrierList`` is the engine's returned list; its ``__eq__`` parks the worker between the engine's return and
  commit admission (the host compares it with its input there).
* The resumed child's spec route and parent are the inputs ``continuation._start`` takes; the parent stand-in mirrors
  the scheduler's own stand-in parent (session id + store). The child build after the fence fails on these stand-ins,
  which is past the behaviour under test (the fence record and the refusals are read back from the real fence).
* Lock-table failures are real SQLite states: a TEMP trigger that skips the first claim's insert (a lost claim with no
  holder on record), one that fails every claim, a corrupt lock row whose non-numeric expiry makes the real claim
  raise ``TypeError``, and a gated trigger that skips the first N lease renewals.
* ``effect_fence._fences`` (a process-global cache) is cleared per example for isolation; it is never written.
* ``agent.compaction.turn.deferral._MAX_WAITS`` is set to 0 for the overflow-defer property, so the turn returns the
  compaction pass's own deferral instead of waiting the holder out and retrying (that wait is pinned in
  ``tests/agent/compaction/test_prepared_and_fence_state_machine_properties.py``).

Properties:

1. Heartbeat: started -> in progress -> terminal edge on the durable row, client heartbeat statuses on the lifecycle key
   only when the phase was announced, a raising touch never changes the outcome, a strict-signature engine runs once
   with the tokens it accepts; direct heartbeat persists the terminal label, republishes over a terminal stamp at start
   and never re-arms after one.
2. Lock: a held lock sits out (lock-skip names the holder, one done edge), a broken lock table fails closed without the
   lock-skip signal, an error raised beneath the lock API fails closed (never open), a lost claim with no holder on
   record is still contention (released at once) and an overflow turn defers on it; two agents compressing one session
   at once never fork it.
3. In-place commit: persisted at once (a later flush adds nothing), durable prune runway cleared atomically, a row
   committed before the lease is kept after the compacted set, an equal copy rewrites nothing; a failed commit restores
   the transcript, the runway (memory + durable) and announces no completion.
4. Fences: a fence cancelled mid-summary leaves the lock reacquirable; a hard stop aborts (writes recover), a late stop
   after the provider returned restores the full compressor state, a stop between the engine's return and commit
   admission wins, a stop never races an admitted commit; an unrelated ``InterruptedError`` propagates; a redirect stays
   protected (a soft interrupt, the redirect's shape); a signature failure releases lock and refresher.
5. Cooldown rollback: a cancelled forced attempt restores the exact durable cooldown row captured under the lease
   (newer, expired, expiring, no deadline); a failing compensating write surfaces and frees the lease; the restore API
   tolerates a deletion during verification and surfaces a write failure.
6. Lease refresher: tolerates fewer than ``ttl/interval`` consecutive failed renewals, stops after exactly that many.
7. Anchor restoration never creates user/user adjacency.
8. Review fork: detached in-memory compaction (store and session binding severed, warm first request, compacted second,
   parent untouched); a fork whose engine cannot detach keeps compression off but its input budget armed.
9. A stale contender adopts the unique rotated child (plugin engine told with the agent's SessionDB).
10. Stall retry: the fresh fence is published on the slot ``hard_interrupt()`` reads only while its attempt owns the top
    registration, and becomes the slot when a newer attempt finishes first.
11. A resumed child's effect fence belongs to the parent conversation across compaction, never to a branch or another
    conversation.
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import pytest
from hypothesis import Phase, example, given, settings, strategies as st

from agent import auxiliary_client as aux
from agent.auxiliary_watchdog.interrupt import AuxiliaryExplicitCancellation, _aux_interrupt_cancel_requested
from agent.compaction.context_compressor import _DB_PERSISTED_MARKER, ContextCompressor
from agent.compaction.conversation_compression import (
    COMPACTION_DONE_STATUS,
    COMPACTION_HEARTBEAT_STATUS,
    CompressionCommitFence,
    is_compaction_progress_status,
)
from agent.compaction.persistence.locks import _CompressionActivityHeartbeat, _CompressionLockLeaseRefresher
from agent.compaction.transcript_anchors import _insert_real_user_anchor
from agent.context_engine import ContextEngine
from agent.session_activity import ActivityProvenance
from persistence.conversation.messages import CooldownSnapshot, NewMessage, ReplaceMode
from persistence.core.errors import PersistenceError
from persistence_assembly import open_persistence, profile_scope
from tests.fakes.fake_llm_provider import Error, FakeLLMServer, Text, ToolCall, write_hermes_home
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import conversation, session_row
from tests.fixtures.storage_seed import seed_messages, seed_session

_SID = "cf-session"
_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_SLOW = settings(max_examples=1, deadline=None, phases=_PHASES)  # agent + store per example: runtime-bound
_SUMMARY = "[CONTEXT COMPACTION] summary"
_WORDS = st.text("abcdefghij ", min_size=1, max_size=30)


# -- harness -----------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture(autouse=True)
def _home(_llm: FakeLLMServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _llm.reset()
    write_hermes_home(Path(os.environ["HERMES_HOME"]), _llm.base_url)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))


class _Engine(ContextCompressor):
    """The shipped compressor; ``script`` (when set) replaces ``compress``; ``on_summary`` runs in the summary call."""

    script: Optional[Callable[[_Engine, list], list]] = None
    on_summary: Optional[Callable[[], Any]] = None
    calls: list[dict[str, Any]]

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context="",
                 bypass_cooldown=False, fresh_summary=False):
        if self.script is None:
            return super().compress(messages, current_tokens=current_tokens, focus_topic=focus_topic, force=force,
                                    memory_context=memory_context, bypass_cooldown=bypass_cooldown,
                                    fresh_summary=fresh_summary)
        self.calls.append({"force": force, "contents": [m.get("content") for m in messages]})
        return self.script(self, messages)

    def _call_summary_llm(self, messages, prompt_started_at, data_use=frozenset()):
        if self.on_summary is not None:
            self.on_summary()
        return "## Goal\nContinue the task."


class _StrictEngine(ContextCompressor):
    """An old plugin signature: ``compress(messages, current_tokens=None)`` only."""

    seen: list

    def compress(self, messages, current_tokens=None):
        self.seen.append(current_tokens)
        return [{"role": "user", "content": "[CONTEXT COMPACTION] strict summary"}, {"role": "user", "content": "tail"}]


class _SignatureBomb:
    calls = 0

    @property
    def __signature__(self):
        raise RuntimeError("signature boom")

    def __call__(self, *_args, **_kwargs):
        type(self).calls += 1
        raise AssertionError("engine must not run after signature failure")


class _BombEngine(ContextCompressor):
    compress = _SignatureBomb()  # type: ignore[assignment]


def _engine(llm: FakeLLMServer, cls: type = _Engine) -> Any:
    engine = cls(model="fake-model", base_url=llm.base_url, api_key="sk-fake-e2e", provider="custom",
                 config_context_length=128_000, quiet_mode=True, threshold_tokens_cap=1_000, protect_first_n=2,
                 protect_last_n=4)
    engine.calls, engine.seen = [], []
    return engine


@contextmanager
def _store(sid: str = _SID, source: str = "cli", **seed: Any) -> Iterator[Any]:
    with tempfile.TemporaryDirectory(prefix="cf-store-", ignore_cleanup_errors=True) as tmp:
        # Durability is not under test: the store's own profile config skips fsync (the runner's TMPDIR is on disk).
        Path(tmp, "config.yaml").write_text("database:\n  synchronous: 'off'\n", encoding="utf-8")
        store = open_persistence(profile_scope(home=Path(tmp)))
        try:
            if sid:
                seed_session(store, sid, source, **seed)
            yield store
        finally:
            store.close()


def _new_agent(llm: FakeLLMServer, store: Any, sid: str = _SID, engine: Any = None) -> Any:
    from run_agent import AIAgent

    agent = AIAgent(base_url=llm.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                    session_id=sid, persistence=store)
    if engine is not None:
        agent.context_compressor = engine
        engine.bind_session_state(agent._session_db, sid, persistence=store)
    return agent


@contextmanager
def _agent(llm: FakeLLMServer, cls: type = _Engine, **seed: Any) -> Iterator[tuple[Any, Any, Any]]:
    with _store(**seed) as store:
        engine = _engine(llm, cls)
        yield _new_agent(llm, store, engine=engine), store, engine


def _holder(store: Any, sid: str = _SID) -> Optional[str]:
    return store.coordination.get_compression_lock_holder(session_id=sid)


def _rows(store: Any, sid: str = _SID) -> list[tuple]:
    """Every stored row of the session, archived ones included."""
    with raw_holder(store)._read_ctx() as conn:
        return [tuple(r) for r in conn.execute(
            "SELECT id, role, content, active, compacted FROM messages WHERE session_id = ? ORDER BY id", (sid,))]


def _children(store: Any, sid: str = _SID) -> int:
    with raw_holder(store)._read_ctx() as conn:
        return len(conn.execute("SELECT id FROM sessions WHERE parent_session_id = ?", (sid,)).fetchall())


def _cooldown_row(store: Any, sid: str = _SID) -> tuple:
    with raw_holder(store)._read_ctx() as conn:
        return tuple(conn.execute("SELECT compression_failure_cooldown_until, compression_failure_error FROM sessions "
                                  "WHERE id = ?", (sid,)).fetchone())


@contextmanager
def _trace(store: Any) -> Iterator[list[str]]:
    """Statements the store's writer connection runs (its own trace hook)."""
    seen: list[str] = []
    conn = raw_holder(store)._conn
    conn.set_trace_callback(seen.append)
    try:
        yield seen
    finally:
        conn.set_trace_callback(None)


@contextmanager
def _trigger(store: Any, ddl: str) -> Iterator[None]:
    """A real SQLite failure mode: a TEMP trigger named ``cf_t`` on the store's writer connection."""
    conn = raw_holder(store)._conn
    conn.execute(ddl)
    try:
        yield
    finally:
        conn.execute("DROP TRIGGER IF EXISTS cf_t")


def _activity(statements: list[str]) -> list[str]:
    return re.findall(r"last_activity_description = '([^']*)'", "\n".join(statements))


def _transcript(n: int, words: str, tag: str = "m") -> list[dict[str, Any]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"{tag}{i} {words}"} for i in range(n)]


def _summary(text: str = _SUMMARY) -> list[dict[str, Any]]:
    return [{"role": "user", "content": text}, {"role": "user", "content": "tail"}]


def _wait_until(predicate: Callable[[], bool], what: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.01)


def _run_in_thread(fn: Callable[[], Any], name: str) -> tuple[threading.Thread, dict[str, Any]]:
    box: dict[str, Any] = {}

    def body() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # recorded for the test body to assert
            box["error"] = exc

    thread = threading.Thread(target=body, name=name, daemon=True)
    thread.start()
    return thread, box


# -- 1. heartbeat ------------------------------------------------------------------------------------------------

_HEARTBEAT_CASES = {  # outcome -> (engine class, terminal edge, client heartbeats expected)
    "commit": (_Engine, "context compression completed", True),
    "raise": (_Engine, "context compression failed", True),
    "quiet": (_Engine, "context compression completed", False),
    "touch_raises": (_Engine, None, True),
    "strict_signature": (_StrictEngine, "context compression completed", True),
}


@pytest.mark.parametrize("outcome", sorted(_HEARTBEAT_CASES))
@_SLOW
@given(n=st.integers(12, 24), words=_WORDS, interval=st.floats(0.1, 0.25), tokens=st.integers(60_000, 150_000))
def test_heartbeat_lifecycle(_llm: FakeLLMServer, outcome: str, n: int, words: str, interval: float,
                             tokens: int) -> None:
    cls, terminal, heartbeats = _HEARTBEAT_CASES[outcome]
    with _agent(_llm, cls) as (agent, store, engine):
        agent._compression_activity_heartbeat_interval = "not-a-number" if outcome == "strict_signature" else interval
        events: list[tuple[str, str]] = []
        agent.status_callback = lambda event, message: events.append((event, str(message)))
        in_progress: list[str] = []

        def script(_engine: Any, _messages: list) -> list:
            _wait_until(lambda: agent._last_activity_desc == "context compression in progress", "a heartbeat tick")
            in_progress.append(agent._last_activity_desc)
            if outcome == "raise":
                raise RuntimeError("compress boom")
            return _summary()

        engine.script = script
        if outcome == "quiet":
            engine.emit_automatic_compaction_status = False
        if outcome == "touch_raises":
            engine.script = lambda _e, _m: (_wait_until(lambda: events.count(
                ("lifecycle", str(COMPACTION_HEARTBEAT_STATUS))) > 0, "a heartbeat status"), _summary())[1]
            agent._touch_activity = lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("touch boom"))
        messages = _transcript(n, words)
        with _trace(store) as statements:
            if outcome == "raise":
                with pytest.raises(RuntimeError, match="compress boom"):
                    agent._compress_context(messages, "sys", approx_tokens=tokens)
                compressed = None
            else:
                compressed, _ = agent._compress_context(messages, "sys", approx_tokens=tokens)
        assert _holder(store) is None
        stamps = [] if outcome == "touch_raises" else _activity(statements)
        if terminal is not None:
            assert stamps[0] == "context compression started" and stamps[-1] == terminal, stamps
        if outcome == "strict_signature":
            assert engine.seen == [tokens]
            assert compressed[0]["content"] == "[CONTEXT COMPACTION] strict summary"
            return
        if compressed is not None:
            assert compressed[0]["content"] == _SUMMARY
        if outcome != "touch_raises":
            assert in_progress == ["context compression in progress"]
        ticks = [e for e in events if e[1] == str(COMPACTION_HEARTBEAT_STATUS)]
        assert is_compaction_progress_status(COMPACTION_HEARTBEAT_STATUS)
        if not heartbeats:
            assert ticks == []
            return
        assert ticks and {event for event, _ in ticks} == {"lifecycle"}
        assert events[0][1] != str(COMPACTION_HEARTBEAT_STATUS)


_TERMINAL = st.sampled_from([ActivityProvenance.AGENT_COMPRESSION_TIMEOUT, ActivityProvenance.AGENT_COMPRESSION_COOLDOWN])


@settings(max_examples=4, deadline=None, phases=_PHASES)
@given(terminal=_TERMINAL, label=st.text("abcdefgh ", min_size=1, max_size=20))
def test_direct_heartbeat_persists_terminal_and_never_rearms(_llm: FakeLLMServer, terminal: ActivityProvenance,
                                                              label: str) -> None:
    from agent.session_activity import reset_session_activity_persist_window

    with _agent(_llm) as (agent, store, _):
        # stop() force-persists the terminal label over an in-progress stamp written inside the 60 s window.
        hb = _CompressionActivityHeartbeat(agent, interval_seconds=3600.0)
        hb.start()
        reset_session_activity_persist_window(agent)
        agent._touch_activity("context compression in progress", provenance=ActivityProvenance.AGENT_COMPRESSION)
        assert session_row(store, _SID)["last_activity_description"] == "context compression in progress"
        hb.stop("context compression completed")
        row = session_row(store, _SID)
        assert (row["last_activity_description"], row["last_activity_provenance"]) == (
            "context compression completed", ActivityProvenance.AGENT_COMPRESSION.value)
        assert agent._last_activity_provenance is ActivityProvenance.AGENT_COMPRESSION

        # A new episode republishes over a terminal stamp.
        agent._touch_activity(f"compression {label}", provenance=terminal)
        hb = _CompressionActivityHeartbeat(agent, interval_seconds=60.0)
        hb.start()
        assert agent._last_activity_desc == "context compression started"
        hb.stop()
        assert (agent._last_activity_desc, agent._last_activity_provenance) == (
            "context compression completed", ActivityProvenance.AGENT_COMPRESSION)

        # A detached heartbeat that saw a terminal stamp stays silent, even once the labels fall back to UNKNOWN.
        agent._touch_activity(f"compression {label}", provenance=terminal)
        hb = _CompressionActivityHeartbeat(agent, interval_seconds=60.0)
        hb._touch("context compression in progress")
        assert agent._last_activity_desc == f"compression {label}"
        agent._touch_activity("calling model")
        hb._touch("context compression in progress")
        hb.stop("context compression completed")
        assert (agent._last_activity_desc, agent._last_activity_provenance) == (
            "calling model", ActivityProvenance.UNKNOWN)


# -- 2. per-session lock -----------------------------------------------------------------------------------------

# A lost claim with no holder on record: the first claim's insert is skipped (as when the winner released before our
# holder lookup), the re-claim succeeds. A broken lock table: every claim fails with a real SQLite error.
_LOST_ONCE = ("CREATE TEMP TRIGGER cf_t BEFORE INSERT ON compression_locks WHEN (SELECT n FROM temp.cf_gate) > 0 "
              "BEGIN UPDATE temp.cf_gate SET n = n - 1; SELECT RAISE(IGNORE); END")
_BROKEN = ("CREATE TEMP TRIGGER cf_t BEFORE INSERT ON compression_locks "
           "BEGIN SELECT RAISE(FAIL, 'simulated lock-table corruption'); END")


@contextmanager
def _lose_first_claims(store: Any, n: int = 1) -> Iterator[None]:
    conn = raw_holder(store)._conn
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS cf_gate (n INTEGER)")
    conn.execute("DELETE FROM temp.cf_gate")
    conn.execute("INSERT INTO temp.cf_gate VALUES (?)", (n,))
    with _trigger(store, _LOST_ONCE):
        yield


_LOCK_MODES = ("held", "broken", "corrupt_row", "lost_then_free")
# A corrupt lock row (non-numeric expiry): the real claim's staleness check raises TypeError beneath the lock API.
_CORRUPT_ROW = ("INSERT INTO compression_locks (session_id, holder, acquired_at, expires_at) "
                "VALUES (?, 'corrupt-holder', 0, 'garbage')")


@pytest.mark.parametrize("mode", _LOCK_MODES)
@_SLOW
@given(n=st.integers(12, 24), words=_WORDS, holder=st.text("abcdefgh", min_size=1, max_size=10))
def test_lock_loser_sits_out_and_only_contention_signals_a_lock_skip(_llm: FakeLLMServer, mode: str, n: int,
                                                                     words: str, holder: str) -> None:
    with _agent(_llm, source="discord") as (agent, store, engine):
        engine.script = lambda _e, _m: _summary()
        events: list[tuple[str, str]] = []
        agent.status_callback = lambda event, message: events.append((event, str(message)))
        if mode == "held":
            assert store.coordination.try_acquire_compression_lock(session_id=_SID, holder=holder, ttl_seconds=60)
        if mode == "corrupt_row":
            raw_holder(store)._execute_write(lambda conn: conn.execute(_CORRUPT_ROW, (_SID,)))
        messages = _transcript(n, words)
        before = _rows(store)
        failure = {"held": nullcontext(), "corrupt_row": nullcontext(), "broken": _trigger(store, _BROKEN),
                   "lost_then_free": _lose_first_claims(store)}[mode]
        with failure:
            returned, _ = agent._compress_context(messages, "sys", approx_tokens=120_000)
        assert returned is messages and engine.calls == []  # an internal error fails closed, never open
        assert agent.session_id == _SID and _children(store) == 0 and _rows(store) == before
        if mode == "corrupt_row":
            return
        assert agent._compression_skipped_due_to_lock == {"held": holder, "broken": None, "lost_then_free": True}[mode]
        assert _holder(store) == (holder if mode == "held" else None)
        if mode == "held":
            assert events.count(("compacted", str(COMPACTION_DONE_STATUS))) == 1


@settings(max_examples=1, deadline=None, phases=_PHASES)
@given(question=st.text("abcdefgh ", min_size=1, max_size=20))
def test_overflow_turn_defers_on_a_lost_claim_with_no_holder(_llm: FakeLLMServer, question: str) -> None:
    """The winner released between our lost claim and the holder lookup: still a lock wait (the overflow turn
    defers), not a broken lock table (which would exhaust and reset the session)."""
    _llm.reset(script=lambda _req: Error(status=413, message="Request entity too large"))
    with pytest.MonkeyPatch.context() as mp, _agent(_llm, source="discord") as (agent, store, engine):
        mp.setattr("agent.compaction.turn.deferral._MAX_WAITS", 0)  # the pass's verdict, not the wait after it
        engine.script = lambda _e, _m: _summary()
        history = [{"role": "user", "content": question}, {"role": "assistant", "content": "answer"}]
        with _lose_first_claims(store, 1):
            result = agent.run_conversation("hello", conversation_history=history)
            gate = raw_holder(store)._conn.execute("SELECT n FROM temp.cf_gate").fetchone()[0]
    assert gate == 0, "the claim never ran"
    assert not result.get("compression_exhausted")
    assert result.get("compression_deferred") is True
    assert engine.calls == []


@_SLOW
@given(n=st.integers(12, 20), words=_WORDS)
def test_concurrent_compressions_of_one_session_never_fork(_llm: FakeLLMServer, n: int, words: str) -> None:
    """Two agents on one session id compress at once: the lock serializes them, one commits in place, the other
    sits out naming the winner, and no child session is minted."""
    with _store(source="discord") as store:
        engines = [_engine(_llm), _engine(_llm)]
        agents = [_new_agent(_llm, store, engine=engine) for engine in engines]
        entered, release = threading.Event(), threading.Event()
        held: list[Optional[str]] = []

        def first(_e: Any, _m: list) -> list:
            held.append(_holder(store))
            entered.set()
            assert release.wait(10)
            return _summary()

        engines[0].script, engines[1].script = first, lambda _e, _m: _summary("[CONTEXT COMPACTION] second")
        winner, box = _run_in_thread(lambda: agents[0]._compress_context(_transcript(n, words), "sys",
                                                                         approx_tokens=120_000), "cf-winner")
        assert entered.wait(10)
        loser_input = _transcript(n, words)
        loser_out, _ = agents[1]._compress_context(loser_input, "sys", approx_tokens=120_000)
        release.set()
        winner.join(10)
        assert not winner.is_alive() and "error" not in box
        assert loser_out is loser_input and engines[1].calls == []
        assert held[0] is not None and agents[1]._compression_skipped_due_to_lock == held[0]
        assert box["value"][0][0]["content"] == _SUMMARY
        assert {a.session_id for a in agents} == {_SID} and _children(store) == 0
        assert [m["content"] for m in conversation(store, _SID)] == [m["content"] for m in box["value"][0]]
        assert _holder(store) is None


# -- 3. in-place commit ------------------------------------------------------------------------------------------

_RUNWAY_CONFIG = {"keep": "value", "_proactive_prune_rearm_tokens": 120_000}


def _persist(store: Any, messages: list[dict[str, Any]], sid: str = _SID) -> list[dict[str, Any]]:
    """Commit ``messages`` and hand back the live list a frontend loads: row ids plus the persisted marker."""
    ids = seed_messages(store, sid, *messages)
    return [dict(m, _row_id=row_id, **{_DB_PERSISTED_MARKER: True}) for m, row_id in zip(messages, ids)]


_COMMIT_MODES = ("plain", "runway", "late_row", "equal_copy")


@pytest.mark.parametrize("mode", _COMMIT_MODES)
@_SLOW
@given(n=st.integers(10, 20), words=_WORDS, late=st.text("abcdefgh ", min_size=1, max_size=20))
def test_in_place_commit(_llm: FakeLLMServer, mode: str, n: int, words: str, late: str) -> None:
    seed = {"model_config": dict(_RUNWAY_CONFIG)} if mode == "runway" else {}
    with _agent(_llm, **seed) as (agent, store, engine):
        old = _transcript(n, words + " " + "x" * 200)
        messages = _persist(store, old) if mode in ("runway", "late_row") else old
        if mode == "late_row":  # another producer commits after the frontend loaded its snapshot, before the lease
            seed_messages(store, _SID, {"role": "user", "content": f"late committed before lease {late}"})
        engine._proactive_prune_rearm_tokens = 120_000
        engine.script = (lambda _e, incoming: list(incoming)) if mode == "equal_copy" else (lambda _e, _m: _summary())
        before = _rows(store)
        compressed, _ = agent._compress_context(messages, "sys", approx_tokens=120_000)
        assert agent.session_id == _SID and _children(store) == 0 and _holder(store) is None
        assert session_row(store, _SID)["end_reason"] is None
        if mode == "equal_copy":
            assert compressed is messages and _rows(store) == before  # nothing archived, nothing re-inserted
            return
        assert compressed is not messages and compressed[0]["content"] == _SUMMARY
        assert engine.calls[0]["contents"] == [m["content"] for m in old]
        stored = [m["content"] for m in conversation(store, _SID)]
        if mode == "late_row":  # the row the engine never saw stays live after the compacted set
            assert stored == [*(m["content"] for m in compressed), f"late committed before lease {late}"]
            return
        assert stored == [m["content"] for m in compressed]
        agent._flush_messages_to_session_db(compressed, None)  # stamped persisted: a later flush adds nothing
        assert [m["content"] for m in conversation(store, _SID)] == stored
        if mode == "runway":
            assert json.loads(session_row(store, _SID)["model_config"]) == {"keep": "value"}


# Every message insert fails inside the commit transaction (installed after the seed).
_COMMIT_FAILS = ("CREATE TEMP TRIGGER cf_t BEFORE INSERT ON messages "
                 "BEGIN SELECT RAISE(FAIL, 'archive boom'); END")


@pytest.mark.parametrize("durable", [False, True], ids=["fresh", "durable"])
@_SLOW
@given(n=st.integers(10, 20), words=_WORDS, force=st.booleans(), runway=st.integers(10_000, 200_000))
def test_failed_in_place_commit_restores_everything_and_announces_nothing(
    _llm: FakeLLMServer, durable: bool, n: int, words: str, force: bool, runway: int,
) -> None:
    config = {"keep": "value", "_proactive_prune_rearm_tokens": runway}
    with _agent(_llm, source="discord", model_config=config) as (agent, store, engine):
        messages = _transcript(n, words)
        if durable:
            messages = _persist(store, messages)
        original = copy.deepcopy(messages)
        engine._proactive_prune_rearm_tokens = runway

        def script(e: Any, _m: list) -> list:
            e._proactive_prune_rearm_tokens = 0
            return _summary()

        engine.script = script
        events: list[tuple[str, str]] = []
        agent.status_callback = lambda event, message: events.append((event, str(message)))
        durable_before = conversation(store, _SID)
        with _trigger(store, _COMMIT_FAILS):
            returned, _ = agent._compress_context(messages, "sys", approx_tokens=120_000, force=force)
        assert len(engine.calls) == 1
        assert returned is messages and messages == original
        assert ("compacted", str(COMPACTION_DONE_STATUS)) not in events
        assert agent.session_id == _SID and _holder(store) is None
        assert engine._proactive_prune_rearm_tokens == runway
        assert conversation(store, _SID) == durable_before
        assert json.loads(session_row(store, _SID)["model_config"]) == config


@_SLOW
@given(n=st.integers(12, 24), words=_WORDS)
def test_fence_cancelled_mid_summary_leaves_lock_reacquirable(_llm: FakeLLMServer, n: int, words: str) -> None:
    """The gateway's hygiene timeout cancels at the commit fence during the summary: nothing changes, the lock is
    free, and the next attempt (a manual /compress) acquires it and commits in place."""
    with _agent(_llm, source="telegram") as (agent, store, engine):
        agent._cached_system_prompt = "sys"
        started, release = threading.Event(), threading.Event()

        def slow(e: Any, _m: list) -> list:
            started.set()
            assert release.wait(10)
            e._proactive_prune_rearm_tokens = 0
            return _summary()

        engine.script, engine._proactive_prune_rearm_tokens = slow, 120_000
        messages, fence = _transcript(n, words), CompressionCommitFence()
        worker, box = _run_in_thread(
            lambda: agent._compress_context(messages, "sys", approx_tokens=120_000, commit_fence=fence), "cf-hygiene")
        assert started.wait(10)
        assert fence.cancel_before_commit() is True
        release.set()
        worker.join(10)
        assert not worker.is_alive() and box["value"][0] is messages
        assert engine._proactive_prune_rearm_tokens == 120_000
        assert _holder(store) is None
        engine.script = lambda _e, _m: _summary("[CONTEXT COMPACTION] retry summary")
        retried, _ = agent._compress_context(messages, "sys", approx_tokens=120_000)
        assert retried is not messages and len(retried) < len(messages)
        assert agent.session_id == _SID and agent._last_compaction_in_place is True and _holder(store) is None


# -- 4. stops, interrupts and the commit fence -------------------------------------------------------------------


class _CommitBarrierList(list):
    """The engine's result: the host's equality check parks here, between the engine's return and commit admission."""

    reached: threading.Event
    proceed: threading.Event

    def __eq__(self, other):
        self.reached.set()
        assert self.proceed.wait(10)
        return super().__eq__(other)

    __hash__ = None  # type: ignore[assignment]


_STOP_MODES = ("abort", "unrelated_interrupted_error", "soft_interrupt", "late_stop", "stop_before_admission")
_STATE_FIELDS = {
    "_previous_summary": "old-summary", "_summary_has_user_turn": False, "compression_count": 4,
    "_last_compression_savings_pct": 37.5, "_ineffective_compression_count": 1, "_anti_thrash_recovery_deadline": 123.0,
    "_fallback_compression_streak": 1, "_verify_compaction_cleared_threshold": False,
    "_last_compression_made_progress": False, "_consecutive_timeout_failures": 2, "_last_summary_dropped_count": 3,
    "_last_summary_fallback_used": True, "_last_compress_aborted": False, "_last_summary_auth_failure": True,
    "_last_summary_network_failure": True, "_last_aux_model_failure_error": "old-aux-error",
    "_last_aux_model_failure_model": "old-aux-model", "_summary_model_fallen_back": True,
    "summary_model": "old-summary-model", "_compression_telemetry_seed": {"seed": [3]},
}

# Owned by the durable cooldown row (authoritative under the lease): restored to their pre-attempt values.
_COOLDOWN_FIELDS = ("_summary_failure_cooldown_until", "_last_summary_error", "_cooldown_persist_failed")


def _stop_script(mode: str, agent: Any, gate: dict[str, threading.Event], seen: dict[str, Any]) -> Callable:
    def script(engine: Any, current: list) -> list:
        if mode == "abort":
            agent.hard_interrupt("stop during the summary")
            seen["cancel_requested"] = _aux_interrupt_cancel_requested()
            current[0]["content"] = "must be rolled back"  # the engine's in-place edit lands on the worker's copy
            raise AuxiliaryExplicitCancellation()
        if mode == "unrelated_interrupted_error":
            current[0]["content"] = "must be rolled back"
            raise InterruptedError("provider syscall interrupted")
        if mode == "soft_interrupt":
            seen["cancel_requested"] = _aux_interrupt_cancel_requested()
            return copy.deepcopy(current)
        if mode == "late_stop":  # the provider succeeded (state mutated), then the stop lands before return
            for name in (*_STATE_FIELDS, *_COOLDOWN_FIELDS):
                setattr(engine, name, f"mutated-{name}")
            gate["reached"].set()
            assert gate["proceed"].wait(10)
            return _summary("[CONTEXT COMPACTION] cancelled summary")
        result = _CommitBarrierList(_summary())
        result.reached, result.proceed = gate["reached"], gate["proceed"]
        return result

    return script


@pytest.mark.parametrize("mode", _STOP_MODES)
@_SLOW
@given(n=st.integers(12, 24), words=_WORDS)
def test_stops_roll_back_and_free_the_session(_llm: FakeLLMServer, mode: str, n: int, words: str) -> None:
    with _agent(_llm, source="tui") as (agent, store, engine):
        agent._cached_system_prompt = "sys"
        gate = {"reached": threading.Event(), "proceed": threading.Event()}
        seen: dict[str, Any] = {}
        engine.script = _stop_script(mode, agent, gate, seen)
        if mode == "late_stop":
            telemetry = {"shared": [1, 2, 3]}
            for name, value in _STATE_FIELDS.items():
                setattr(engine, name, copy.deepcopy(value))
            engine._last_compression_telemetry = engine._active_compression_telemetry = telemetry
            cooldown_before = {k: vars(engine)[k] for k in _COOLDOWN_FIELDS}
        if mode == "soft_interrupt":  # a redirect's shape: interrupt requested, no message, no hard-cancel event
            assert agent.interrupt()
            assert agent._interrupt_requested and agent._interrupt_message is None
        messages, before = _transcript(n, words), _rows(store)
        original = copy.deepcopy(messages)
        run = lambda: agent._compress_context(messages, "sys", approx_tokens=120_000)
        if mode == "unrelated_interrupted_error":
            with pytest.raises(InterruptedError, match="provider syscall interrupted"):
                run()
        elif mode in ("late_stop", "stop_before_admission"):
            worker, box = _run_in_thread(run, f"cf-{mode}")
            assert gate["reached"].wait(10)
            agent.hard_interrupt(f"stop: {mode}")
            gate["proceed"].set()
            worker.join(10)
            assert not worker.is_alive() and "error" not in box
            assert box["value"][0] is messages
        else:
            returned, _ = run()
            assert returned == original
        assert messages == original and _rows(store) == before and _holder(store) is None
        if mode in ("abort", "soft_interrupt"):
            assert seen["cancel_requested"] is (mode == "abort")
        if mode == "late_stop":
            assert {name: vars(engine)[name] for name in _STATE_FIELDS} == _STATE_FIELDS
            assert {k: vars(engine)[k] for k in _COOLDOWN_FIELDS} == cooldown_before
            assert engine._active_compression_telemetry is engine._last_compression_telemetry
            assert engine._last_compression_telemetry == {"shared": [1, 2, 3]}
        agent.clear_interrupt()
        seed_messages(store, _SID, {"role": "assistant", "content": "writes recovered"})
        if mode == "late_stop":  # the retry after the stop commits normally
            engine.script = lambda _e, _m: _summary("[CONTEXT COMPACTION] retry summary")
            retried, _ = agent._compress_context(messages, "sys", approx_tokens=120_000)
            assert retried is not messages and retried[0]["content"] == "[CONTEXT COMPACTION] retry summary"


@_SLOW
@given(n=st.integers(12, 24), words=_WORDS)
def test_hard_stop_waits_for_an_admitted_commit(_llm: FakeLLMServer, n: int, words: str) -> None:
    """A surfaced stop never races a commit already admitted: it returns only after the commit landed."""
    with _agent(_llm, source="tui") as (agent, store, engine):
        agent._cached_system_prompt = "sys"
        engine.script = lambda _e, _m: _summary()
        commit_started, allow_commit = threading.Event(), threading.Event()
        fences: list[Any] = []

        def park_archive(statement: str) -> None:
            if statement.startswith("UPDATE messages SET active = 0, compacted = 1") and not commit_started.is_set():
                fences.append(agent._active_compression_commit_fence)
                commit_started.set()
                assert allow_commit.wait(10)

        conn = raw_holder(store)._conn
        conn.set_trace_callback(park_archive)
        try:
            messages = _transcript(n, words)
            compression, box = _run_in_thread(
                lambda: agent._compress_context(messages, "sys", approx_tokens=120_000), "cf-admitted")
            assert commit_started.wait(10)
            assert fences[0] is not None and fences[0].commit_in_flight
            stop, _stop_box = _run_in_thread(lambda: agent.hard_interrupt("stop after commit admission"), "cf-stop")
            stop.join(0.3)
            stop_waited = stop.is_alive()  # recorded while the commit is still parked
            allow_commit.set()
            compression.join(10)
            stop.join(10)
        finally:
            allow_commit.set()
            conn.set_trace_callback(None)
        assert stop_waited, "hard_interrupt returned while an admitted commit was still running"
        assert not compression.is_alive() and not stop.is_alive()
        assert box["value"][0][0]["content"] == _SUMMARY
        assert agent._hard_interrupt_requested.is_set() and _holder(store) is None
        agent.clear_interrupt()


@settings(max_examples=1, deadline=None, phases=_PHASES)
@given(n=st.integers(12, 20))
def test_signature_failure_releases_lock_and_refresher(_llm: FakeLLMServer, n: int) -> None:
    """Capability inspection failing after the lease was taken: the error surfaces, the engine never runs, the lock
    and its lease refresher are both released."""
    with _agent(_llm, _BombEngine, source="discord") as (agent, store, _):
        agent._compression_lock_refresh_interval = 0.1
        _SignatureBomb.calls = 0
        with _trace(store) as statements, pytest.raises(RuntimeError, match="signature boom"):
            agent._compress_context(_transcript(n, "w"), "sys", approx_tokens=120_000)
        assert _SignatureBomb.calls == 0 and _holder(store) is None
        assert any(s.startswith("UPDATE compression_locks SET expires_at") for s in statements), "refresher never ran"
        _wait_until(lambda: not any(t.name == "compression-lock-refresh" for t in threading.enumerate()),
                    "the lease refresher to stop", timeout=3.0)


# -- 6. lease refresher ------------------------------------------------------------------------------------------

_RENEW_FAILS = ("CREATE TEMP TRIGGER cf_t BEFORE UPDATE OF expires_at ON compression_locks "
                "WHEN (SELECT n FROM temp.cf_gate) > 0 BEGIN UPDATE temp.cf_gate SET n = n - 1; SELECT RAISE(IGNORE); END")


@settings(max_examples=8, deadline=None, phases=_PHASES)
@given(cap=st.integers(1, 4), failures=st.integers(0, 8))
@example(cap=3, failures=2)  # transient: one short of the cap
@example(cap=3, failures=3)  # persistent: exactly the cap
def test_lease_refresher_tolerates_transient_failures_and_stops_within_one_ttl(cap: int, failures: int) -> None:
    interval, ttl = 0.1, cap * 0.1 + 0.05
    with _store() as store:
        assert store.coordination.try_acquire_compression_lock(session_id=_SID, holder="h", ttl_seconds=60)
        conn = raw_holder(store)._conn
        conn.execute("CREATE TEMP TABLE IF NOT EXISTS cf_gate (n INTEGER)")
        conn.execute("DELETE FROM temp.cf_gate")
        conn.execute("INSERT INTO temp.cf_gate VALUES (?)", (failures,))
        with _trigger(store, _RENEW_FAILS), _trace(store) as statements:
            refresher = _CompressionLockLeaseRefresher(None, _SID, "h", ttl_seconds=ttl,
                                                       refresh_interval_seconds=interval, store=store).start()
            try:
                assert refresher._max_consecutive_failures == cap and cap * interval <= ttl
                if failures < cap:  # recovers: still renewing after the failed run
                    _wait_until(lambda: len({s for s in statements if s.startswith("UPDATE compression_locks")})
                                >= failures + 2, "renewals after recovery")
                    assert refresher._thread.is_alive()
                else:
                    refresher._thread.join(ttl + 2.0)
                    assert not refresher._thread.is_alive()
            finally:
                refresher.stop()
            # One renewal = one statement text (each carries its own expires_at); trigger steps repeat the text.
            renewals = sorted({s for s in statements if s.startswith("UPDATE compression_locks")})
        if failures >= cap:
            assert len(renewals) == cap
        assert not refresher._thread.is_alive()


# -- 5. cooldown rollback ----------------------------------------------------------------------------------------

# case -> deadline offset; "no_deadline" is a present row with an error but no deadline.
_COOLDOWN_CASES = {"newer": None, "expired": -10.0, "expiring": 0.05, "no_deadline": None}
_COOLDOWN_WRITE_FAILS = ("CREATE TEMP TRIGGER cf_t BEFORE UPDATE OF compression_failure_cooldown_until ON sessions "
                         "BEGIN SELECT RAISE(FAIL, 'forced rollback write failure'); END")


def _forced_cancel(agent: Any, store: Any, seen: list, *, wait_past: Optional[float] = None,
                   break_rollback: bool = False) -> Callable[[], None]:
    """The summary call of a forced attempt (which already cleared the cooldown): the user stops it there."""
    def on_summary() -> None:
        seen.append(_cooldown_row(store))
        if wait_past is not None:  # the expiring deadline must pass before the stop
            while time.time() <= wait_past:
                time.sleep(0.005)  # health: allow HX013 -- the cooldown deadline passing IS the case under test
        if break_rollback:
            raw_holder(store)._conn.execute(_COOLDOWN_WRITE_FAILS)
        agent.hard_interrupt("stop the forced compaction")
        raise AuxiliaryExplicitCancellation()

    return on_summary


@pytest.mark.parametrize("case", sorted(_COOLDOWN_CASES))
@_SLOW
@given(n=st.integers(24, 30), words=st.text("abcdefghij ", min_size=60, max_size=120),
       error=st.text("abcdefgh -", min_size=1, max_size=20))
def test_cancelled_forced_attempt_restores_the_exact_durable_cooldown(
    _llm: FakeLLMServer, case: str, n: int, words: str, error: str,
) -> None:
    with _store() as store:
        stale_engine = _engine(_llm)
        stale = _new_agent(_llm, store, engine=stale_engine)  # binds first: no local cooldown
        assert stale_engine._summary_failure_cooldown_until == 0.0
        deadline = None
        if case == "newer":  # another agent persists a newer cooldown before this attempt takes the lease
            writer = _new_agent(_llm, store, engine=_engine(_llm))
            writer.context_compressor._record_compression_failure_cooldown(120.0, f"newer {error}")
        else:
            offset = _COOLDOWN_CASES[case]
            deadline = None if offset is None else time.time() + offset
            store.messages.restore_compression_cooldown(_SID, CooldownSnapshot(True, deadline, f"exact {error}"))
            stale_engine._cooldown_persist_failed = True  # a stale local marker must not suppress the restore
        before_row, before = _cooldown_row(store), store.messages.read_compression_cooldown_snapshot(_SID)
        stale_engine._compression_telemetry_seed = {"seed": ["truly-pre-attempt"]}
        stale_engine._previous_summary = "pre-attempt-summary"
        at_summary: list[tuple] = []
        stale_engine.on_summary = _forced_cancel(stale, store, at_summary,
                                                 wait_past=deadline if case == "expiring" else None)
        messages = _transcript(n, words)
        returned, _ = stale._compress_context(messages, "sys", approx_tokens=120_000, force=True)
        stale.clear_interrupt()
        assert at_summary == [(None, None)], "the forced attempt must have cleared the row before the stop"
        assert returned is messages
        assert _cooldown_row(store) == before_row
        assert store.messages.read_compression_cooldown_snapshot(_SID) == before
        assert _holder(store) is None
        assert stale_engine._compression_telemetry_seed == {"seed": ["truly-pre-attempt"]}
        assert stale_engine._previous_summary == "pre-attempt-summary"
        if case == "newer":
            assert stale_engine._summary_failure_cooldown_until > time.monotonic()
            assert stale_engine._last_summary_error == f"newer {error}" and stale_engine._cooldown_persist_failed is False
            future = _new_agent(_llm, store, engine=_engine(_llm))
            active = future.context_compressor.get_active_compression_failure_cooldown(refresh=True)
            assert active is not None and active["error"] == f"newer {error}"


@settings(max_examples=1, deadline=None, phases=_PHASES)
@given(n=st.integers(24, 30), words=st.text("abcdefghij ", min_size=60, max_size=120))
def test_failed_cooldown_rollback_surfaces_and_frees_the_lease(_llm: FakeLLMServer, n: int, words: str) -> None:
    """A compensating write that fails cannot masquerade as a mutation-free cancel."""
    with _store() as store:
        store.messages.record_compression_cooldown(_SID, time.time() + 120.0, "must-restore")
        agent2 = _new_agent(_llm, store, engine=_engine(_llm))  # bound after the row exists
        engine = agent2.context_compressor
        at_summary: list[tuple] = []
        engine.on_summary = _forced_cancel(agent2, store, at_summary, break_rollback=True)
        try:
            with pytest.raises((PersistenceError, sqlite3.Error)):
                agent2._compress_context(_transcript(n, words), "sys", approx_tokens=120_000, force=True)
        finally:
            raw_holder(store)._conn.execute("DROP TRIGGER IF EXISTS cf_t")
            agent2.clear_interrupt()
        assert at_summary == [(None, None)] and _holder(store) is None


_RESTORE_FAILURES = {
    "deleted_during_verification": ("CREATE TEMP TRIGGER cf_t AFTER UPDATE OF compression_failure_cooldown_until "
                                    "ON sessions BEGIN DELETE FROM sessions WHERE id = NEW.id; END"),
    "write_fails": _COOLDOWN_WRITE_FAILS,
}


@pytest.mark.parametrize("failure", sorted(_RESTORE_FAILURES))
@settings(max_examples=4, deadline=None, phases=_PHASES)
@given(offset=st.one_of(st.none(), st.floats(-100.0, 100.0)), error=st.one_of(st.none(), st.text("abc", max_size=8)))
def test_cooldown_restore_api_tolerates_deletion_and_surfaces_write_failures(
    failure: str, offset: Optional[float], error: Optional[str],
) -> None:
    with _store() as store:
        snapshot = CooldownSnapshot(True, None if offset is None else time.time() + offset, error)
        with _trigger(store, _RESTORE_FAILURES[failure]):
            if failure == "write_fails":
                with pytest.raises(PersistenceError, match="forced rollback write failure") as raised:
                    store.messages.restore_compression_cooldown(_SID, snapshot)
                assert isinstance(raised.value.__cause__, sqlite3.Error)
                return
            store.messages.restore_compression_cooldown(_SID, snapshot)  # an intentional no-op, not an error
        assert store.messages.read_compression_cooldown_snapshot(_SID).present is False


# -- 7. anchor restoration ---------------------------------------------------------------------------------------

_ROW_KINDS = {
    "summary": lambda i: {"role": "assistant", "content": f"summary {i}"},
    "truncation": lambda i: {"role": "user", "content": f"[System: Your previous response was truncated {i}]",
                             "_empty_recovery_synthetic": True},
    "todo": lambda i: {"role": "user", "content": "[Your active task list was preserved across context compression]",
                       "_todo_snapshot_synthetic": True},
}
_SCAFFOLD = ("truncation", "todo")


@settings(max_examples=60, deadline=None)
@given(kinds=st.lists(st.sampled_from(sorted(_ROW_KINDS)), min_size=1, max_size=6), ask=st.text("ABCDEFGH ", min_size=1,
                                                                                               max_size=20))
@example(kinds=["truncation", "summary", "todo"], ask="REAL HUMAN ASK")
@example(kinds=["todo"], ask="REAL HUMAN ASK")
def test_restored_anchor_never_creates_consecutive_user_roles(kinds: list[str], ask: str) -> None:
    rows = [_ROW_KINDS[k](i) for i, k in enumerate(kinds)]
    if any(a["role"] == b["role"] == "user" for a, b in itertools.pairwise(rows)):
        return  # the input itself must alternate
    anchor = {"role": "user", "content": f"REAL {ask}"}
    _insert_real_user_anchor(rows, dict(anchor))
    roles = [m["role"] for m in rows]
    assert not any(a == b == "user" for a, b in itertools.pairwise(roles)), rows
    assert any(str(m.get("content", "")).startswith(anchor["content"]) for m in rows)
    if all(k in _SCAFFOLD for k in kinds) and len(kinds) == 1:  # scaffolding only: merged, leading with the ask
        assert len(rows) == 1 and rows[0]["content"].startswith(anchor["content"])
        assert not rows[0].get("_todo_snapshot_synthetic")


# -- 9. a stale contender adopts the rotated child ---------------------------------------------------------------


class _PluginEngine(ContextEngine):
    """A third-party engine: records compress calls and session starts."""

    def __init__(self) -> None:
        self.compression_count = 0
        self.compress_calls = 0
        self.starts: list[tuple[tuple, dict[str, Any]]] = []

    @property
    def name(self) -> str:
        return "cf-plugin"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        return None

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        self.compress_calls += 1
        return messages

    def on_session_start(self, *args: Any, **kwargs: Any) -> None:
        self.starts.append((args, dict(kwargs)))


@settings(max_examples=2, deadline=None, phases=_PHASES)
@given(tail=st.text("abcdefgh ", min_size=1, max_size=30), stale=st.text("xyz ", min_size=1, max_size=30))
def test_stale_contender_adopts_the_unique_rotated_child(_llm: FakeLLMServer, tail: str, stale: str) -> None:
    parent, child = "STALE_PARENT", "CANONICAL_CHILD"
    with _store(sid=parent, source="webui") as store:
        store.sessions.end(parent, "compression")
        seed_session(store, child, "webui", parent_session_id=parent)
        compacted = [{"role": "user", "content": _SUMMARY}, {"role": "assistant", "content": f"compacted {tail}"}]
        store.messages.replace_transcript(child, [NewMessage.from_live(m) for m in compacted], ReplaceMode.DESTRUCTIVE)
        engine = _PluginEngine()
        agent = _new_agent(_llm, store, sid=parent)
        agent.context_compressor = engine
        recovered, _ = agent._compress_context(
            [{"role": "user", "content": stale}, {"role": "assistant", "content": "x" * 1000}], "sys",
            approx_tokens=120_000)
        assert agent.session_id == child and engine.compress_calls == 0
        assert [(m["role"], m["content"]) for m in recovered] == [(m["role"], m["content"]) for m in compacted]
        assert agent._session_db_created is True and agent._flushed_db_message_session_id == child
        assert agent._last_flushed_db_idx == len(recovered)
        starts = [s for s in engine.starts if s[1].get("boundary_reason") == "compression"]
        assert len(starts) == 1
        args, kwargs = starts[0]
        assert args == (child,) and kwargs["old_session_id"] == parent
        # A context engine other than the built-in compressor gets the agent's SessionDB over the store's profile.
        assert kwargs["session_db"] is agent._context_engine_session_db
        assert kwargs["session_db"].get_session(child) == store.sessions.get(child).as_session_row()


# -- 8. review fork ----------------------------------------------------------------------------------------------

_NO_DETACH_PLUGIN = '''
from agent.context_engine import ContextEngine


class NoDetachEngine(ContextEngine):
    """A third-party engine that cannot sever its session binding."""

    compression_count = 0

    @property
    def name(self):
        return "cf_nodetach"

    def update_from_response(self, usage):
        return None

    def should_compress(self, prompt_tokens=None):
        return False

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        return messages

    def bind_session_state(self, session_db=None, session_id="", **kwargs):
        if session_db is None:
            raise RuntimeError("detachment boom")


def register(ctx):
    ctx.register_context_engine(NoDetachEngine())
'''


def _session_shape(store: Any, sid: str) -> tuple:
    with raw_holder(store)._read_ctx() as conn:
        return tuple(conn.execute("SELECT id, parent_session_id, ended_at, end_reason FROM sessions WHERE id = ?",
                                  (sid,)).fetchone())


@pytest.mark.parametrize("engine", ["compressor", "cannot_detach"])
@settings(max_examples=1, deadline=None, phases=_PHASES)
@given(iterations=st.integers(2, 8))
def test_review_fork_detaches_compaction_or_keeps_it_off(_llm: FakeLLMServer, engine: str, iterations: int) -> None:
    from agent.background_review import build_cache_parity_fork

    home = Path(os.environ["HERMES_HOME"])
    if engine == "cannot_detach":
        plugin = home / "plugins" / "cf_nodetach"
        plugin.mkdir(parents=True, exist_ok=True)
        (plugin / "__init__.py").write_text(_NO_DETACH_PLUGIN, encoding="utf-8")
        write_hermes_home(home, _llm.base_url, extra_config="context:\n  engine: cf_nodetach\n")
    with _store(source="discord") as store:
        parent = _new_agent(_llm, store)
        assert type(parent.context_compressor).__name__ == (
            "NoDetachEngine" if engine == "cannot_detach" else type(parent.context_compressor).__name__)
        fork, _runtime, routed = build_cache_parity_fork(parent, None, max_iterations=iterations)
        assert not routed and fork.session_id == _SID and fork._session_db is None
        assert isinstance(fork._review_input_token_budget, int) and fork._review_input_token_budget > 0
        if engine == "cannot_detach":  # fail closed: compaction stays off, the review's own budget still bounds it
            assert type(fork.context_compressor).__name__ == "NoDetachEngine"
            assert fork.compression_enabled is False
            return
        assert fork.compression_enabled is True and fork.compression_in_place is True
        assert fork._review_defer_compaction_before_first_response is True
        assert fork.context_compressor._session_db is None and fork.context_compressor._session_id == ""


@settings(max_examples=1, deadline=None, phases=_PHASES)
@given(turns=st.integers(20, 26))
def test_review_fork_compacts_its_snapshot_in_memory_and_leaves_the_parent_alone(_llm: FakeLLMServer,
                                                                                turns: int) -> None:
    """A threshold-crossing review replays the snapshot warm on request one, compacts in memory before request two,
    and the parent's transcript, row and child graph are unchanged."""
    import agent.background_review as br

    mains = {"n": 0}

    def prompt_tokens(request: dict[str, Any]) -> int:
        if request.get("tools"):
            mains["n"] += 1
            return 126_000 if mains["n"] == 1 else 1_000  # request one reports a threshold-crossing usage
        return 500

    _llm.reset(script=[ToolCall("search_files", {"pattern": "zz-none"}), Text("review complete")],
               prompt_tokens_fn=prompt_tokens)
    with _store(source="discord") as store:
        seed_messages(store, _SID, {"role": "user", "content": "durable parent turn"})
        parent = _new_agent(_llm, store)
        parent._cached_system_prompt = "stable parent prompt"
        rows_before, shape_before = _rows(store), _session_shape(store, _SID)
        snapshot = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"review turn {i} " + "x" * 200}
                    for i in range(turns)]
        # The review's aggregate input budget is a task input; generous here so the compaction, not it, bounds request two.
        br._run_review_in_thread(parent, snapshot, "review this conversation", task_cfg={"max_input_tokens": 10**9})
        main = _llm.main_requests()
        assert len(main) == 2, [len(r["messages"]) for r in main]
        first = [str(m.get("content", "")) for m in main[0]["messages"]]
        second = [str(m.get("content", "")) for m in main[1]["messages"]]
        middle = f"review turn {turns // 2} "  # a replayed snapshot row, not a mention inside the summary
        assert any(text.startswith(middle) for text in first), "request one must replay the full snapshot (warm read)"
        assert not any(text.startswith(middle) for text in second), "request two still replays the snapshot's middle"
        assert any(r for r in _llm.aux_requests() if "review turn" in json.dumps(r.get("messages"))), "no summary"
        assert parent.session_id == _SID and _rows(store) == rows_before
        assert _session_shape(store, _SID) == shape_before and _children(store) == 0


# -- 10. stall retry publishes its fence only while it owns the top registration --------------------------------

_HARD_CEILING = "compression:\n  context_timeout_seconds: 0\n  context_hard_ceiling_seconds: 2\n"


@pytest.mark.parametrize("newer_attempt", [False, True], ids=["own_slot", "newer_attempt_live"])
@settings(max_examples=1, deadline=None, phases=_PHASES)
@given(n=st.integers(12, 18), words=_WORDS)
def test_stall_retry_fence_is_published_only_while_its_attempt_owns_the_slot(
    _llm: FakeLLMServer, newer_attempt: bool, n: int, words: str,
) -> None:
    """The primary stalls past the hard ceiling (an over-window request, so the deterministic retry runs). The retry's
    fresh fence becomes the slot ``hard_interrupt()`` reads only while the stalled attempt is the newest live one; a
    newer attempt keeps its slot, and the retry fence takes over once that attempt finishes first."""
    write_hermes_home(Path(os.environ["HERMES_HOME"]), _llm.base_url, extra_config=_HARD_CEILING)
    with _agent(_llm) as (agent, _, engine):
        primary_in, never = threading.Event(), threading.Event()
        b_blocked, b_proceed = threading.Event(), threading.Event()
        fence_b = CompressionCommitFence()
        slots: dict[str, Any] = {}

        def status(_event: str, _message: Any) -> None:  # attempt B parks in its start announcement (pre-lease)
            if threading.current_thread().name == "cf-attempt-b" and not b_blocked.is_set():
                b_blocked.set()
                assert b_proceed.wait(10)

        agent.status_callback = status

        def script(_e: Any, messages: list) -> list:
            own = [c for c in engine.calls if str(c["contents"][0]).startswith("a0 ")]
            if len(own) == 1:  # A's primary: publish its fence, wait for B (if any), then hang past the ceiling
                slots["primary"] = agent._active_compression_commit_fence
                primary_in.set()
                if newer_attempt:
                    assert b_blocked.wait(10)
                # A cooperative provider call: it hangs until the host's ceiling cancels the fence, then aborts.
                _wait_until(lambda: slots["primary"].is_cancelled or never.is_set(), "the host's cancel", 30)
                raise AuxiliaryExplicitCancellation()
            slots["b_live"] = newer_attempt and not b_proceed.is_set()
            slots["retry_while_b"] = agent._active_compression_commit_fence
            if newer_attempt:
                b_proceed.set()
                b_thread.join(10)
                slots["retry_after_b"] = agent._active_compression_commit_fence
            return _summary()

        engine.script = script
        a_thread, a_box = _run_in_thread(
            lambda: agent._compress_context(_transcript(n, words, "a"), "sys", approx_tokens=200_000), "cf-attempt-a")
        try:
            assert primary_in.wait(10)
            if newer_attempt:
                b_thread, b_box = _run_in_thread(lambda: agent._compress_context(
                    _transcript(n, words, "b"), "sys", approx_tokens=200_000, commit_fence=fence_b), "cf-attempt-b")
            a_thread.join(30)
        finally:
            never.set()
            b_proceed.set()
        assert not a_thread.is_alive() and "error" not in a_box
        assert a_box["value"][0][0]["content"] == _SUMMARY, "the deterministic retry must commit"
        primary, retry = slots["primary"], slots["retry_while_b"]
        assert isinstance(primary, CompressionCommitFence) and primary.is_cancelled
        if not newer_attempt:
            assert isinstance(retry, CompressionCommitFence) and retry is not primary and not retry.is_cancelled
            return
        assert slots["b_live"], "attempt B must still be live when the retry runs"
        assert retry is fence_b, "the retry clobbered a newer live attempt's fence"
        after = slots["retry_after_b"]
        assert isinstance(after, CompressionCommitFence) and after not in (primary, fence_b)
        assert "error" not in b_box


# -- 11. a resumed child's effect fence belongs to the parent conversation ----------------------------------------


class _Route:
    """The resume spec's route input (the routing boundary); refused by no backend."""

    creds = {"provider": "custom", "model": "m"}
    error = None


def _resume_as(store: Any, sid: str, parent_sid: str) -> Any:
    from agent.subagents import continuation

    parent = type("Parent", (), {"session_id": parent_sid, "_session_db": store, "persistence": None})()
    spec = {"route": _Route(), "session_id": "child-s", "goal": "file the ticket"}
    try:
        return continuation._start(sid, "go on", spec, parent, background=True)
    except ValueError as exc:
        if "different parent" in str(exc):
            raise
        return exc
    except Exception as exc:  # the child build on the stand-in parent fails past the fence: recorded, not raised
        return exc


@settings(max_examples=3, deadline=None, phases=_PHASES)
@given(ticket=st.text("ABC0123-", min_size=1, max_size=8), strangers=st.permutations(["p-branch", "other"]))
def test_resumed_child_fence_owner_is_the_conversation_across_compaction(ticket: str, strangers: list[str]) -> None:
    from agent.subagents import effect_fence

    sid = "sa-owner-1"
    effect_fence._fences.clear()
    try:
        with _store(sid="p-root") as store:
            store.sessions.end("p-root", "compression")
            seed_session(store, "p-tip", "cli", parent_session_id="p-root")  # its compression continuation
            seed_session(store, "p-branch", "cli", parent_session_id="p-root", model_config={"_branched_from": "p-root"})
            seed_session(store, "other", "cli")
            seed_session(store, "child-s", "subagent", parent_session_id="p-root",
                         model_config={"_delegate_from": "p-root"})
            call = {"id": "call_1", "type": "function",
                    "function": {"name": "remote_submit", "arguments": json.dumps({"ticket": ticket})}}
            store.messages.append("child-s", NewMessage(role="user", content="file the ticket"))
            store.messages.append("child-s", NewMessage(role="assistant", content="", tool_calls=(call,)))  # lost result
            home = Path(store.scope.profile_dir)  # the fence record lives in the owning profile's home
            # The scheduler's stand-in on the dispatch-time segment fences the uncertain write.
            first = _resume_as(store, sid, "p-root")
            assert not isinstance(first, tuple) or first[0] is not None, first
            assert effect_fence._load(sid, home=home)["owner"] == "p-root"
            # The parent compacted (newest segment) and continues the child itself: same owner, the fence governs.
            again = _resume_as(store, sid, "p-tip")
            assert not isinstance(again, tuple) or again[0] is not None, again
            assert effect_fence.refusal("child-s", "remote_submit", {"ticket": ticket})
            for stranger in strangers:  # a branch of that conversation, or another one, never inherits it
                with pytest.raises(ValueError, match="different parent"):
                    _resume_as(store, sid, stranger)
            assert effect_fence._load(sid, home=home)["owner"] == "p-root"
    finally:
        effect_fence._fences.clear()
