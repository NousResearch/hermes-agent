"""Zero-mock Hypothesis properties for compression attempts, deadlines, the fast lane and compaction storage.

Each section builds real production objects (``AIAgent``, ``ContextCompressor``, ``CompressionCommitFence``,
SQLite stores, the kanban dashboard router) and talks to the loopback ``FakeLLMServer`` for every model call.
No ``unittest.mock``, no patched production attributes, no source reading. Slow loopback examples run with
shrinking off so a failure reports its first falsifying example.

Attempt ownership, stall ladder, prompt reading, fast lane
----------------------------------------------------------

Zero-mock properties for compression attempt ownership, the stall ladder, prompt-reading deadlines and
the non-reasoning compression fast lane.

Everything here runs production code against real inputs: real ``ContextCompressor`` / ``ContextEngine``
instances, real ``CompressionCommitFence`` objects, real SQLite stores opened with ``open_persistence``, real
``AIAgent`` instances and real OpenAI SDK clients talking to the loopback ``FakeLLMServer``. Time is never
patched: clocks are passed through the constructors that accept them (``CompressionCommitFence(monotonic=...)``,
``PromptReadingClock(started, clock)``, ``_ChatStreamAccumulator(clock=...)``), or the test waits on real time
with small budgets and ``threading.Event`` handshakes. Interleavings are made deterministic with real
mechanisms: a responder blocking on an Event, a snapshot value whose ``__deepcopy__`` claims the compressor
(the restore copies its input), and a second SQLite connection holding the store's write lock.

Properties:

1. Attempt ownership (state machine): generations are monotonic per engine; only the newest generation's
   restore lands; only the installing generation (or an unstamped clear) clears the cancellation check; a caller
   whose generation lost the compressor unwinds as a cancellation, keyed on the working marker once published.
   A claim landing inside the restore body voids the write; the durable cooldown row and the in-memory restore
   are one unit against claims on that engine while claims on other engines never wait.
2. Two real overlapping dispatches on one compressor: the detached primary's late success, failure or hard
   cancel never writes or rolls back summary state the fallback committed; an outer engine can drive a
   never-claimed inner compressor.
3. Stall ladder: a first stall keeps the transcript and reports the timeout; a repeated stall (or an over-window
   request on its first stall) commits the deterministic fallback summary with no further summary call; a
   worker that settles unchanged at the deadline, or commits unchanged across it, still takes the deterministic
   rung on a fresh fence with no overlap; a configured chain route cannot spend a budget the primary burned.
4. Prompt reading: only strictly increasing read counts earn time, each stretch bounded by the wall time and the
   server's own clock; that time pushes the shared fence deadline (never a closed one); a stream may outlive a
   ceiling shorter than its reading but not its generation budget; loopback calls get suspend credit, others do
   not; the async retry and fallback relays keep it.
5. Fast lane: certification requires an explicit route, a disabled reasoning spelling and a matching
   destination; certified routes send the native disable shape without a token cap; uncertified primary or
   fallback routes receive neither; latency stamps are ordered and survive the protected worker thread.

SQLite lock refresh, compaction writer work, kanban compact board
-----------------------------------------------------------------

Zero-mock properties replacing three legacy files.

* SQLite compression-lock refresh (was ``tests/persistence_sqlite/coordination/test_compression_lock_refresh.py``):
  a state machine over acquire/refresh/release by several holders on the real store, checked against the real
  ``compression_locks`` row. Expiry is placed with real TTLs (a negative TTL is a lease that already lapsed, a long
  one cannot lapse while the machine runs), so no clock is faked.
* Compaction writer work, #173523 (was ``tests/persistence_sqlite/conversation_store/test_compaction_writer_work.py``):
  the message rows whose bodies the writer connection reads during a compaction, recorded with sqlite3's own
  ``set_trace_callback`` on the real writer connection, do not grow with the archive or with every carried tail; and
  a write given ``check_display_keys``' result leaves the same rows as a walk of the whole chat.
* Kanban compact board (was ``tests/plugins/test_kanban_board_compact.py``): ``GET /board?cards=compact`` draws the
  same cards as the full board, and the full board is unchanged for callers that do not ask.

"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import json
import os
import re
import sqlite3
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, Phase, event, example, given, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule, run_state_machine_as_test
from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletionChunk

import agent.compaction.conversation_compression as _g3_cc_module
from agent.auxiliary_client import AuxiliaryExplicitCancellation, _ChatStreamAccumulator, _aux_dispatch, _aux_provider_response, _aux_thread_local_hook, _call_fallback_candidate_async, _call_fallback_candidate_sync, _create_with_progress_once, _current_aux_stream_deadline, _get_task_extra_body, _notify_aux_dispatch, _notify_aux_provider_response, _relay_async_completion, _relay_aux_call_scope, _run_protected_sync_provider_call, aux_interrupt_protection, aux_progress_hook, call_llm, resolve_compression_fast_lane
from agent.auxiliary_task_config import session_auxiliary_scope
from agent.compaction._stall_record import _record_host_timeout_failure
from agent.compaction.attempt import _attempt_slots, _mark_compressor_working_attempt
from agent.compaction.context_compressor import ContextCompressor, DETERMINISTIC_SUMMARY_ROUTE, SUMMARY_PREFIX, pin_summary_route, take_deterministic_summary_pin, take_pinned_summary_route
from agent.compaction.conversation_compression import CompressionCommitFence, _COMPRESSOR_ATTEMPT_GENERATION, _await_worker_within_budget, _claim_compressor_attempt, _clear_compression_cancelled_check_if_owner, _install_compression_cancelled_check, _raise_if_stale_attempt, _restore_compressor_attempt_state, _run_summary_dispatch, _snapshot_compressor_attempt_state, run_compress_context_with_progress_timeout
from agent.compaction.persistence.locks import _record_stall_interrupted_backoff, compression_call_clock, compression_deadline_scope, context_compression_timed_out, effective_ceiling, resolve_context_compression_timeouts
from agent.context_engine import ContextEngine
from agent.local_prompt_progress import PromptReadingClock, prompt_reading_hook
from hermes_cli import kanban_db as _g4_kb
from hermes_cli.plugin_isolation import import_user_code
from hermes_constants import get_hermes_home
from persistence.sqlite import SQLiteBackend, _registry as _g4_registry
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import messages as _g4_messages
from persistence.sqlite.conversation._store.display_reconcile import check_display_keys, reconcile_display_orders
from persistence.sqlite.conversation._store.sessions import create_session
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.contracts._scopes import profile_scope as _g4_profile_scope
from tests.fakes.fake_llm_provider import Error, FakeLLMServer, Hang, Text, write_hermes_home
from tests.fixtures.storage_seed import seed_session
from tests.waiting import wait_until


# ====================================================================================================
# Section: attempt ownership, stall ladder, prompt reading, fast lane
# ====================================================================================================

_G3_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_G3_FAST = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_G3_SLOW = settings(max_examples=2, deadline=None, phases=_G3_PHASES,
                    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
_G3_SID = "g3-session"
_G3_HANDSHAKE = 15.0  # backstop for Event waits; every handshake normally completes in milliseconds


# --------------------------------------------------------------------------------------------- shared harness


@pytest.fixture(scope="module")
def g3_llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


def _g3_home(srv: FakeLLMServer, extra_config: str = "") -> None:
    """Route this test's isolated ``HERMES_HOME`` (main model and auto auxiliary) to the loopback."""
    write_hermes_home(Path(os.environ["HERMES_HOME"]), srv.base_url, extra_config=extra_config)


@contextlib.contextmanager
def _g3_agent(srv: FakeLLMServer) -> Iterator[Any]:
    """A real ``AIAgent`` on the loopback with a private real store (seeded session), closed on exit."""
    with tempfile.TemporaryDirectory(prefix="g3-store-") as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)))
        try:
            seed_session(store, _G3_SID, "cli")
            agent = AIAgent(
                base_url=srv.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                session_id=_G3_SID, persistence=store,
            )
            agent._compression_feasibility_checked = True
            agent.compression_in_place = True
            agent._cached_system_prompt = "sys"
            agent.context_compressor.threshold_tokens = 1_000
            yield agent
        finally:
            store.close()


def _g3_transcript(tag: str, n: int = 40, words: int = 300) -> list[dict[str, Any]]:
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"{tag}{i} " + ("lorem ipsum " * words)}
        for i in range(n)
    ]


def _g3_is_title_request(body: dict) -> bool:
    """Session auto-titling shares the auxiliary lane; it is not a summary call."""
    return any("You name chat sessions" in str(m.get("content")) for m in body.get("messages") or [])


def _g3_summary_requests(srv: FakeLLMServer) -> list[dict]:
    return [body for body in srv.aux_requests() if not _g3_is_title_request(body)]


def _g3_summary_responder(summary) -> Any:
    """Answer titles at once; route every summary request to ``summary(body)``."""
    return lambda body: Text("G3 title") if _g3_is_title_request(body) else summary(body)


def _g3_summary_rows(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [m for m in messages if isinstance(m.get("content"), str) and SUMMARY_PREFIX in m["content"]]


def _g3_wait_workers_settled() -> None:
    """A fence-cancelled worker keeps unwinding after the host returns; its admission slot frees only when it
    has returned, so a free pool means every late write has landed."""
    deadline = time.monotonic() + 30.0
    while _g3_cc_module._compress_admitted_count and time.monotonic() < deadline:
        time.sleep(0.01)
    assert _g3_cc_module._compress_admitted_count == 0, "a cancelled compression worker never finished unwinding"


@dataclass(eq=False)  # identity-hashed like any engine instance, so ownership can be kept beside it
class _G3PluginEngine(ContextEngine):
    """A real plugin ``ContextEngine`` that does not declare ``AttemptOwner``: ownership lives beside it."""

    inner: Any = None
    _previous_summary: Any = "plugin-era summary"
    _last_summary_error: Any = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def name(self) -> str:
        return "g3-plugin-engine"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        return None

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        self.calls.append({"current_tokens": current_tokens, "force": force})
        if self.inner is None:
            return messages
        return self.inner.compress(messages, current_tokens=current_tokens, force=force)


def _g3_builtin_compressor() -> ContextCompressor:
    compressor = ContextCompressor(
        model="fake-model", quiet_mode=True, protect_first_n=2, protect_last_n=2, abort_on_summary_failure=False,
    )
    compressor.context_length = 100_000
    return compressor


# ================================================================ 1. attempt ownership: state machine (pure)


class _G3AttemptOwnershipMachine(RuleBasedStateMachine):
    """Claims, installs, clears, snapshots, restores, working markers and stale checks against a real built-in
    compressor and a real plugin engine. Model: generation monotonic per engine; restore lands only for the
    current generation; a clear is refused only when a different generation installed the check."""

    def __init__(self) -> None:
        super().__init__()
        self.engines = {"builtin": _g3_builtin_compressor(), "plugin": _G3PluginEngine()}
        for engine in self.engines.values():
            engine._previous_summary = "initial"
        self.model = {key: {"gen": 0, "owner": None, "check": None, "marker": None, "summary": "initial"}
                      for key in self.engines}
        self.attempts: list[tuple[str, int, dict[str, Any], str]] = []
        self.counter = 0

    def _gen_choice(self, data: st.DataObject, key: str, label: str) -> int:
        return data.draw(st.integers(0, self.model[key]["gen"] + 1), label=label)

    @rule(key=st.sampled_from(["builtin", "plugin"]))
    def begin_attempt(self, key: str) -> None:
        engine, model = self.engines[key], self.model[key]
        snapshot = _snapshot_compressor_attempt_state(engine)
        generation = _claim_compressor_attempt(engine)
        assert generation == model["gen"] + 1
        model["gen"] = generation
        self.attempts.append((key, generation, snapshot, model["summary"]))

    @rule(key=st.sampled_from(["builtin", "plugin"]), value=st.text(max_size=6))
    def attempt_writes_summary(self, key: str, value: str) -> None:
        self.engines[key]._previous_summary = value
        self.model[key]["summary"] = value

    @rule(data=st.data(), key=st.sampled_from(["builtin", "plugin"]))
    def install_check(self, data: st.DataObject, key: str) -> None:
        generation = self._gen_choice(data, key, "install_gen")
        self.counter += 1
        tag = self.counter

        def check() -> int:
            return tag

        _install_compression_cancelled_check(self.engines[key], check, generation)
        self.model[key].update(owner=generation, check=check)

    @rule(data=st.data(), key=st.sampled_from(["builtin", "plugin"]))
    def clear_check(self, data: st.DataObject, key: str) -> None:
        generation = self._gen_choice(data, key, "clear_gen")
        model = self.model[key]
        expected = not (model["owner"] is not None and generation and model["owner"] != generation)
        assert _clear_compression_cancelled_check_if_owner(self.engines[key], generation) is expected
        if expected:
            model.update(owner=None, check=None)

    @precondition(lambda self: self.attempts)
    @rule(data=st.data())
    def restore(self, data: st.DataObject) -> None:
        key, generation, snapshot, summary_before = data.draw(st.sampled_from(self.attempts), label="attempt")
        _restore_compressor_attempt_state(
            self.engines[key], snapshot, durable_cooldown_authoritative=False, attempt_generation=generation,
        )
        if generation == self.model[key]["gen"]:
            self.model[key]["summary"] = summary_before

    @rule(data=st.data(), key=st.sampled_from(["builtin", "plugin"]))
    def publish_working_marker(self, data: st.DataObject, key: str) -> None:
        generation = data.draw(st.integers(1, self.model[key]["gen"] + 1), label="working_gen")
        _mark_compressor_working_attempt(self.engines[key], generation)
        self.model[key]["marker"] = generation

    @rule(data=st.data(), key=st.sampled_from(["builtin", "plugin"]))
    def caller_checks_staleness(self, data: st.DataObject, key: str) -> None:
        caller = data.draw(st.one_of(st.none(), st.integers(0, self.model[key]["gen"] + 1)), label="caller_gen")
        model = self.model[key]
        if not caller:
            stale = False
        elif model["marker"] is None:
            stale = bool(model["gen"]) and model["gen"] != caller
        else:
            stale = model["marker"] != caller
        token = _COMPRESSOR_ATTEMPT_GENERATION.set(caller)
        try:
            if stale:
                with pytest.raises(AuxiliaryExplicitCancellation):
                    _raise_if_stale_attempt(self.engines[key])
            else:
                _raise_if_stale_attempt(self.engines[key])
        finally:
            _COMPRESSOR_ATTEMPT_GENERATION.reset(token)

    @invariant()
    def matches_model(self) -> None:
        for key, engine in self.engines.items():
            slots, model = _attempt_slots(engine), self.model[key]
            assert slots is not None
            assert slots._compression_attempt_generation == model["gen"]
            assert slots._compression_cancelled_check is model["check"]
            assert slots._compression_cancelled_check_owner == model["owner"]
            assert engine._previous_summary == model["summary"]


_G3AttemptOwnershipMachine.TestCase.settings = settings(
    max_examples=40, stateful_step_count=25, deadline=None, suppress_health_check=[HealthCheck.too_slow],
)
test_g3_attempt_ownership_state_machine = _G3AttemptOwnershipMachine.TestCase


class _G3ClaimOnCopy:
    """A snapshot value: copying it (the restore deep-copies its input after the entry check) lets the
    successor attempt claim the compressor at exactly that point."""

    def __init__(self, engine: Any, value: Any) -> None:
        self.engine, self.value, self.claims = engine, value, []

    def __deepcopy__(self, memo: dict) -> Any:
        if not self.claims:
            self.claims.append(_claim_compressor_attempt(self.engine))
        return self.value


@_G3_FAST
@given(
    kind=st.sampled_from(["builtin", "plugin"]), before=st.text(max_size=8), live=st.text(max_size=8),
    telemetry=st.dictionaries(st.sampled_from(["a", "b", "c"]), st.integers(0, 9), max_size=3),
    claim_mid_restore=st.booleans(),
)
def test_g3_a_claim_landing_inside_the_restore_body_voids_the_write(kind, before, live, telemetry, claim_mid_restore):
    engine = _g3_builtin_compressor() if kind == "builtin" else _G3PluginEngine()
    generation = _claim_compressor_attempt(engine)
    engine._previous_summary = live
    engine._last_compression_telemetry = {"live": True}
    value = _G3ClaimOnCopy(engine, dict(telemetry)) if claim_mid_restore else dict(telemetry)
    snapshot = {"_previous_summary": before, "_last_compression_telemetry": value}

    _restore_compressor_attempt_state(engine, snapshot, durable_cooldown_authoritative=False,
                                      attempt_generation=generation)

    if claim_mid_restore:
        assert value.claims == [generation + 1]
        assert (engine._previous_summary, engine._last_compression_telemetry) == (live, {"live": True})
    else:
        assert (engine._previous_summary, engine._last_compression_telemetry) == (before, telemetry)


# ---------------------------------------------------- durable rollback atomicity against a real SQLite store


def _g3_store_db_path(home: Path) -> Path:
    candidates = sorted(home.rglob("state.db"))
    assert candidates, f"no state.db under {home}"
    return candidates[0]


@contextlib.contextmanager
def _g3_bound_compressor() -> Iterator[tuple[ContextCompressor, Path]]:
    with tempfile.TemporaryDirectory(prefix="g3-cooldown-") as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)))
        try:
            seed_session(store, _G3_SID, "cli")
            compressor = _g3_builtin_compressor()
            compressor._session_db, compressor._session_id, compressor._persistence = store, _G3_SID, store
            yield compressor, _g3_store_db_path(Path(tmp))
        finally:
            store.close()


@settings(max_examples=3, deadline=None, phases=_G3_PHASES, suppress_health_check=[HealthCheck.too_slow])
@given(error=st.sampled_from([None, "backoff:stalled:x", "summary timed out"]), remaining=st.floats(30.0, 900.0))
def test_g3_durable_cooldown_row_and_restore_are_one_unit_against_claims(error, remaining):
    hold = 0.4
    with _g3_bound_compressor() as (compressor, db_path):
        other = _g3_builtin_compressor()
        generation = _claim_compressor_attempt(compressor)
        compressor._previous_summary = "fallback-era"
        snapshot = {
            "_summary_failure_cooldown_until": time.monotonic() + remaining,
            "_previous_summary": "primary-era", "_last_summary_error": error, "_cooldown_persist_failed": False,
        }
        blocker = sqlite3.connect(str(db_path), timeout=30, isolation_level=None)
        blocker.execute("BEGIN IMMEDIATE")  # a sibling writer holds the store's write lock
        restored, claimed, other_claimed = threading.Event(), [], []
        restorer = threading.Thread(target=lambda: (_restore_compressor_attempt_state(
            compressor, snapshot, durable_cooldown_authoritative=None, attempt_generation=generation),
            restored.set()), daemon=True)
        restorer.start()
        assert not restored.wait(hold / 2), "the durable cooldown write did not wait for the store's write lock"
        # Record what the claimant sees once it owns the compressor, not when the wrapper's notification ran.
        claimer = threading.Thread(target=lambda: claimed.append(
            (_claim_compressor_attempt(compressor), compressor._previous_summary == "primary-era")), daemon=True)
        claimer.start()
        other_thread = threading.Thread(target=lambda: other_claimed.append(
            (_claim_compressor_attempt(other), restored.is_set())), daemon=True)
        other_thread.start()
        other_thread.join(_G3_HANDSHAKE)
        claimer.join(hold / 2)
        assert claimed == [], "a claim on this compressor slipped between the durable row and the restore"
        blocker.execute("ROLLBACK")
        blocker.close()
        restorer.join(_G3_HANDSHAKE)
        claimer.join(_G3_HANDSHAKE)

        assert other_claimed == [(1, False)], "a busy store write stalled a claim on an unrelated compressor"
        assert claimed == [(generation + 1, True)]
        assert compressor._previous_summary == "primary-era"
        found, persisted = compressor._durable_read(
            "get_compression_failure_cooldown_row", "cooldown row", None, None)
        assert found is True and persisted is not None


# ------------------------------------------- host timeout record vs the cancelled worker's rollback (real store)


def _g3_assert_one_host_timeout_on_record(compressor: ContextCompressor, kind: str, strikes: int) -> None:
    """The host's timeout record is the newest fact in memory and in the durable row."""
    assert compressor._consecutive_timeout_failures == strikes
    assert compressor._summary_failure_cooldown_until > time.monotonic()
    assert (compressor._last_summary_error or "").startswith(f"backoff:{kind}:")
    row = compressor._session_db.messages.read_compression_cooldown_snapshot(_G3_SID)
    assert row.until is not None and row.until > time.time()
    assert (row.error or "").startswith(f"backoff:{kind}:")


def _g3_host_timeout_kind(compressor: ContextCompressor) -> str:
    """Which host branch recorded the timeout (idle stall or total ceiling); fails when nothing is on record."""
    error = compressor._last_summary_error or ""
    assert error.startswith(("backoff:stalled:", "backoff:ceiling_exhausted:")), f"no host timeout on record: {error!r}"
    return error.split(":")[1]


@settings(max_examples=16, deadline=None, phases=_G3_PHASES, suppress_health_check=[HealthCheck.too_slow])
@given(order=st.sampled_from(["host_first", "worker_first", "host_during_rollback", "superseded"]),
       kind=st.sampled_from(["stalled", "ceiling_exhausted"]), prior=st.integers(0, 2))
def test_g3_a_cancelled_workers_rollback_keeps_the_hosts_timeout_record(order, kind, prior):
    """The host gives up on a worker it does not join, records the timeout, and the worker's pre-attempt rollback
    lands afterwards (or first, or while the host writes, or after a fallback claimed the compressor). Every order
    ends as a joined worker does: the attempt's own writes rolled back, then exactly one host strike and cooldown."""
    with _g3_bound_compressor() as (compressor, db_path):
        compressor._consecutive_timeout_failures = prior
        compressor._previous_summary = "committed summary"
        snapshot = _snapshot_compressor_attempt_state(compressor)
        generation = _claim_compressor_attempt(compressor)
        compressor._previous_summary = "uncommitted attempt summary"

        def host() -> None:
            _record_host_timeout_failure(compressor, f"host timeout ({kind})", kind)

        def rollback() -> None:
            _restore_compressor_attempt_state(compressor, snapshot, attempt_generation=generation)

        if order == "host_first":
            host()
            rollback()
        elif order == "worker_first":
            rollback()
            host()
        elif order == "superseded":
            assert _claim_compressor_attempt(compressor) == generation + 1  # the stall fallback took over
            host()
            rollback()
        else:
            # A sibling writer holds the store's write lock, so the rollback sits inside its durable write while
            # the host records; the host's record and the rollback cannot interleave field by field.
            blocker = sqlite3.connect(str(db_path), timeout=30, isolation_level=None)
            blocker.execute("BEGIN IMMEDIATE")
            rolling = threading.Thread(target=rollback, daemon=True)
            rolling.start()
            rolling.join(0.2)
            assert rolling.is_alive(), "the rollback's durable write did not wait for the store's write lock"
            recording = threading.Thread(target=host, daemon=True)
            recording.start()
            recording.join(0.2)
            blocker.execute("ROLLBACK")
            blocker.close()
            rolling.join(_G3_HANDSHAKE)
            recording.join(_G3_HANDSHAKE)
            assert not rolling.is_alive() and not recording.is_alive()

        _g3_assert_one_host_timeout_on_record(compressor, kind, prior + 1)
        expected_summary = "uncommitted attempt summary" if order == "superseded" else "committed summary"
        assert compressor._previous_summary == expected_summary, "the rollback still undoes the attempt's own writes"
        rollback()  # a second rollback by the same attempt is idempotent: still one host strike
        _g3_assert_one_host_timeout_on_record(compressor, kind, prior + 1)


# ============================================ 2. two real overlapping dispatches on one compressor (loopback)


@pytest.mark.parametrize("late", ["success", "failure", "hard_cancel"])
@_G3_SLOW
@given(pre_summary=st.sampled_from(["pre-attempt summary", "## Goal\nearlier handoff"]),
       tag=st.sampled_from(["a", "q"]))
def test_g3_a_detached_primary_never_writes_after_the_fallback_committed(g3_llm, late, pre_summary, tag):
    _g3_home(g3_llm)
    a_in_llm, b_done = threading.Event(), threading.Event()
    lock, seen = threading.Lock(), []

    def responder(_req: dict) -> Any:
        with lock:
            seen.append(b_done.is_set())
            first = len(seen) == 1
        if first:
            a_in_llm.set()
            b_done.wait(_G3_HANDSHAKE)
            return {"success": Text("## Goal\nstale-era summary"), "failure": Error(400, "late primary failure"),
                    "hard_cancel": Hang(2.0)}[late]
        if not b_done.is_set():
            return Text("## Goal\nfallback summary")
        return Error(400, "late primary retry")

    g3_llm.reset(aux=_g3_summary_responder(responder))
    with _g3_agent(g3_llm) as agent:
        compressor = agent.context_compressor
        compressor._previous_summary = pre_summary
        messages = _g3_transcript(tag, n=24, words=60)
        kwargs = {"current_tokens": 999_999, "force": True}
        a_cancel = threading.Event()
        outcome: list[str] = []

        def attempt_a() -> None:
            try:
                _run_summary_dispatch(agent, messages, compressor.compress, kwargs, commit_fence=None,
                                      attempt_generation=1, hard_cancel_event=a_cancel)
                outcome.append("returned")
            except AuxiliaryExplicitCancellation:
                outcome.append("cancelled")
            except BaseException as exc:  # recorded and asserted below
                outcome.append(f"{type(exc).__name__}: {exc}")

        assert _claim_compressor_attempt(compressor) == 1
        thread = threading.Thread(target=attempt_a, daemon=True)
        thread.start()
        try:
            assert a_in_llm.wait(_G3_HANDSHAKE)
            assert _claim_compressor_attempt(compressor) == 2
            _run_summary_dispatch(agent, messages, compressor.compress, kwargs, commit_fence=None,
                                  attempt_generation=2, hard_cancel_event=None)
            fallback_summary = compressor._previous_summary
            assert fallback_summary and "fallback summary" in fallback_summary
        finally:
            if late == "hard_cancel":
                a_cancel.set()
            b_done.set()
            thread.join(_G3_HANDSHAKE)

        assert outcome == ["cancelled"]
        assert compressor._previous_summary == fallback_summary
        assert "stale-era" not in compressor._previous_summary


@_G3_SLOW
@given(tag=st.sampled_from(["d", "e"]))
def test_g3_an_outer_attempt_can_drive_a_never_claimed_inner_compressor(g3_llm, tag):
    _g3_home(g3_llm)
    g3_llm.reset(aux=_g3_summary_responder(lambda _req: Text("## Goal\ndelegated summary")))
    with _g3_agent(g3_llm) as agent:
        inner = agent.context_compressor
        engine = _G3PluginEngine(inner=inner)
        agent.context_compressor = engine
        messages = _g3_transcript(tag, n=24, words=60)
        generation = _claim_compressor_attempt(engine)

        compressed = _run_summary_dispatch(agent, messages, engine.compress, {"current_tokens": 999_999, "force": True},
                                           commit_fence=None, attempt_generation=generation, hard_cancel_event=None)

        assert compressed != messages
        assert inner._previous_summary and "delegated summary" in inner._previous_summary
        assert len(engine.calls) == 1


# ============================================================================ 3. stall ladder (deterministic rung)

# The aux compression request timeout has a 300 s production floor, and the idle watchdog is clamped up to it, so
# a short idle window is not configurable. The opt-in ``compression.context_hard_ceiling_seconds`` has no floor:
# with the idle watchdog disabled it becomes the host's idle window AND total ceiling, which is exactly a stalled
# summary route seen by the real host. The deterministic retry keeps its own (equal) budget by design.
_G3_STALL_CONFIG = (
    "compression:\n  context_timeout_seconds: 0\n  context_hard_ceiling_seconds: 2\n"
    "auxiliary:\n  compression:\n    fallback_chain: []\n"
)
_G3_STALL_SETTINGS = settings(max_examples=1, deadline=None, phases=_G3_PHASES,
                              suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])


@_G3_STALL_SETTINGS
@given(tag=st.sampled_from(["m", "k"]), approx_tokens=st.integers(40_000, 90_000))
def test_g3_a_repeated_stall_commits_the_deterministic_fallback_summary(g3_llm, tag, approx_tokens):
    _g3_home(g3_llm, _G3_STALL_CONFIG)
    g3_llm.reset(aux=_g3_summary_responder(lambda _req: Hang(3.0)))
    with _g3_agent(g3_llm) as agent:
        compressor = agent.context_compressor
        live = _g3_transcript(tag)

        first, _ = agent._compress_context(live, "sys", approx_tokens=approx_tokens)
        assert first is live, "a first stall keeps the transcript"
        assert len(_g3_summary_requests(g3_llm)) == 1, "no deterministic rung on the FIRST stall"
        assert context_compression_timed_out(agent) is True

        _g3_wait_workers_settled()
        # Whichever host branch fired (idle stall or total ceiling: equal with the idle watchdog off), the cancelled
        # worker's rollback cannot erase the host's record: exactly one strike with its cooldown, in memory and on disk.
        kind = _g3_host_timeout_kind(compressor)
        _g3_assert_one_host_timeout_on_record(compressor, kind, 1)
        # The cooldown lapses with exactly that one stall on record (a regression that needs more stalls fails here).
        compressor._summary_failure_cooldown_until = 0.0
        compressor._session_db.messages.clear_compression_cooldown(compressor._session_id)
        g3_llm.reset(aux=_g3_summary_responder(lambda _req: Hang(3.0)))

        second, _ = agent._compress_context(live, "sys", approx_tokens=approx_tokens)

        assert second is not live and len(second) < len(live)
        assert len(_g3_summary_rows(second)) == 1, "the deterministic fallback summary is the committed handoff"
        assert len(_g3_summary_requests(g3_llm)) == 1, "the deterministic rung makes no summary LLM call"
        assert context_compression_timed_out(agent) is not True
        _g3_wait_workers_settled()


class _G3RollbackWaitsForHost(dict):
    """Stands in for the telemetry seed (a dict) in the compressor's attempt snapshot. The attempt deep-copies its
    snapshot when it begins and the rollback deep-copies it again before taking the compressor's lock; every copy
    after the first, off the host thread, waits until the host's timeout record is on disk. That pins the order the
    host cannot prevent once it stops waiting for a worker: the worker's rollback lands after the host's record."""

    def __init__(self, landed: Any, host: threading.Thread, copies: list, held: list) -> None:
        super().__init__()
        self.landed, self.host, self.copies, self.held = landed, host, copies, held

    def __deepcopy__(self, memo: dict) -> _G3RollbackWaitsForHost:
        if threading.current_thread() is not self.host:
            self.copies.append(None)
            if len(self.copies) > 1:
                # A timeout is recorded as ``held`` False and asserted by the test, not raised inside the worker.
                with contextlib.suppress(AssertionError):
                    wait_until(self.landed, timeout=_G3_HANDSHAKE, interval=0.005, what="the host's timeout record")
                self.held.append(self.landed())
        return _G3RollbackWaitsForHost(self.landed, self.host, self.copies, self.held)


@_G3_STALL_SETTINGS
@given(tag=st.sampled_from(["r", "s"]), approx_tokens=st.integers(40_000, 90_000))
def test_g3_a_cancelled_worker_rolling_back_after_the_host_keeps_the_stall_backoff(g3_llm, tag, approx_tokens):
    """The real host gives up on a stalled summary (idle watchdog off, hard ceiling on), records the stall and
    returns; the cancelled worker's rollback is held until that record is on disk. The strike and cooldown survive
    in memory and in SQLite, and the worker's own re-arm (gated on the disabled idle window) is not needed."""
    _g3_home(g3_llm, _G3_STALL_CONFIG)
    g3_llm.reset(aux=_g3_summary_responder(lambda _req: Hang(3.0)))
    with _g3_agent(g3_llm) as agent:
        compressor = agent.context_compressor
        messages_store = compressor._session_db.messages
        held: list[bool] = []
        compressor._compression_telemetry_seed = _G3RollbackWaitsForHost(
            lambda: messages_store.read_compression_cooldown_snapshot(_G3_SID).until is not None,
            threading.current_thread(), [], held)
        live = _g3_transcript(tag)

        out, _ = agent._compress_context(live, "sys", approx_tokens=approx_tokens)
        _g3_wait_workers_settled()

        assert out is live, "a first stall keeps the transcript"
        assert context_compression_timed_out(agent) is True
        assert held and all(held), "the worker's rollback ran before the host's record reached the store"
        kind = _g3_host_timeout_kind(compressor)
        _g3_assert_one_host_timeout_on_record(compressor, kind, 1)


_G3_IDLE_WATCHDOG_CONFIG = "compression:\n  context_timeout_seconds: 120\n"


@settings(max_examples=6, deadline=None, phases=_G3_PHASES,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(order=st.sampled_from(["host_first", "worker_first", "no_host"]), prior=st.integers(0, 2))
def test_g3_one_stall_adds_one_strike_with_the_idle_watchdog_on(g3_llm, order, prior):
    """With the idle watchdog on, the cancelled worker re-arms its own ``stall_interrupted`` backoff after its
    rollback once the idle window has elapsed. When the host already recorded the stall (and the rollback replayed
    it), that re-arm must not add a second strike; when the worker records first, the host's later record must not
    either. A stall the host never recorded (a late /stop) still gets the worker's strike."""
    _g3_home(g3_llm, _G3_IDLE_WATCHDOG_CONFIG)
    idle, _ceiling = resolve_context_compression_timeouts()
    assert idle > 0, "the idle watchdog is on"
    with _g3_agent(g3_llm) as agent:
        compressor = agent.context_compressor
        compressor._consecutive_timeout_failures = prior
        compressor._previous_summary = "committed summary"
        snapshot = _snapshot_compressor_attempt_state(compressor)
        generation = _claim_compressor_attempt(compressor)
        compressor._previous_summary = "uncommitted attempt summary"
        live = _g3_transcript("i")

        def host() -> None:
            _record_host_timeout_failure(compressor, "host compress_context timeout (no summary progress)", "stalled")

        def worker() -> bool:
            _restore_compressor_attempt_state(compressor, snapshot, attempt_generation=generation)
            # The attempt began longer than one idle window ago, so the worker sees its own stall.
            return _record_stall_interrupted_backoff(
                agent, commit_fence=None, started_at=time.monotonic() - idle - 1.0, messages=live,
                approx_tokens=50_000, attempt_generation=generation)

        if order == "host_first":
            host()
            assert worker() is True, "the stall's backoff is on record (the host's), so telemetry still says so"
            kind = "stalled"
        elif order == "worker_first":
            assert worker() is True
            host()
            kind = "stall_interrupted"
        else:
            assert worker() is True
            kind = "stall_interrupted"

        _g3_assert_one_host_timeout_on_record(compressor, kind, prior + 1)
        assert compressor._previous_summary == "committed summary", "the rollback still undoes the attempt's own writes"


@_G3_STALL_SETTINGS
@given(tag=st.sampled_from(["w", "v"]), window=st.sampled_from([32_000, 64_000]), over=st.integers(1, 20_000))
def test_g3_an_over_window_request_commits_the_deterministic_fallback_on_its_first_stall(g3_llm, tag, window, over):
    _g3_home(g3_llm, _G3_STALL_CONFIG)
    g3_llm.reset(aux=_g3_summary_responder(lambda _req: Hang(3.0)))
    with _g3_agent(g3_llm) as agent:
        agent.context_compressor.context_length = window
        live = _g3_transcript(tag)

        out, _ = agent._compress_context(live, "sys", approx_tokens=window + over)

        assert len(_g3_summary_requests(g3_llm)) == 1, "the deterministic rung makes no second summary LLM call"
        assert out is not live and len(out) < len(live)
        assert len(_g3_summary_rows(out)) == 1
        assert context_compression_timed_out(agent) is not True
        _g3_wait_workers_settled()


_G3_ROUTES = st.fixed_dictionaries({
    "provider": st.sampled_from(["custom", "openrouter", "ollama"]), "model": st.text("abcxyz-", min_size=1, max_size=8),
    "label": st.text("abc[]()0", max_size=10),
}, optional={"deterministic": st.sampled_from([False, None, "yes", 1])})


@_G3_FAST
@given(route=_G3_ROUTES, nested=st.booleans())
def test_g3_the_deterministic_pin_is_single_use_and_a_real_route_is_left_alone(route, nested):
    assert take_deterministic_summary_pin() is False
    with pin_summary_route(dict(route)):
        assert take_deterministic_summary_pin() is False, "a real route is never mistaken for the sentinel"
        if nested:
            with pin_summary_route(dict(DETERMINISTIC_SUMMARY_ROUTE)):
                assert take_deterministic_summary_pin() is True
                assert take_deterministic_summary_pin() is False, "single use"
                assert take_pinned_summary_route() is None
        assert take_pinned_summary_route() == route, "the outer pin survives (re-entrant restore)"
        assert take_pinned_summary_route() is None, "single use"
    with pin_summary_route(dict(DETERMINISTIC_SUMMARY_ROUTE)):
        assert take_deterministic_summary_pin() is True
        assert take_deterministic_summary_pin() is False
    assert take_deterministic_summary_pin() is False


def _g3_pinned_label() -> str | None:
    route = take_pinned_summary_route()
    return None if route is None else route.get("label")


@settings(max_examples=6, deadline=None, phases=_G3_PHASES, suppress_health_check=[HealthCheck.too_slow])
@given(over_window=st.booleans(), chain=st.booleans(), idle=st.sampled_from([0.05, 0.1]))
def test_g3_a_worker_settling_unchanged_at_the_deadline_still_takes_the_stall_ladder(over_window, chain, idle):
    original = [{"role": "user", "content": "keep-me"}]
    recovered = [{"role": "assistant", "content": "compressed"}]
    attempts: list[tuple[str, str | None]] = []
    causes: list[tuple] = []
    timeouts: list[tuple] = []

    def primary_worker(fence: CompressionCommitFence):
        attempts.append(("primary", _g3_pinned_label()))
        wait_until(lambda: fence.deadline_exceeded, timeout=_G3_HANDSHAKE, interval=0.001)
        return original, "unchanged"

    def fallback_worker(_fence: CompressionCommitFence):
        attempts.append(("fallback", _g3_pinned_label()))
        return recovered, "compressed-prompt"

    entries = [{"provider": "custom", "model": "backup", "base_url": "http://127.0.0.1:9/v1", "api_key": "sk-b"}]
    with session_auxiliary_scope({"compression": {"fallback_chain": entries if chain else []}}):
        msgs, prompt = run_compress_context_with_progress_timeout(
            worker=primary_worker, fallback_worker=fallback_worker, messages=original,
            system_prompt_fallback="degraded-prompt", idle_timeout_seconds=idle, total_ceiling_seconds=idle,
            request_exceeds_window=over_window,
            on_timeout_cause=lambda *cause: causes.append(cause), on_timeout=lambda *args: timeouts.append(args),
        )

    assert causes == [(True, False)]
    if over_window:
        # The chain route cannot spend the budget the primary burned; the deterministic rung keeps its own.
        assert (msgs, prompt) == (recovered, "compressed-prompt") and msgs is recovered
        assert attempts == [("primary", None), ("fallback", DETERMINISTIC_SUMMARY_ROUTE["label"])]
        assert timeouts == []
    else:
        assert msgs is original and prompt == "degraded-prompt"
        assert attempts == [("primary", None)]
        assert len(timeouts) == 1


@settings(max_examples=4, deadline=None, phases=_G3_PHASES, suppress_health_check=[HealthCheck.too_slow])
@given(hold_past_deadline=st.sampled_from([0.02, 0.06, 0.12]), ceiling=st.sampled_from([0.05, 0.08]))
def test_g3_an_unchanged_commit_held_across_the_deadline_retries_on_a_fresh_fence_without_overlap(
    hold_past_deadline, ceiling,
):
    original = [{"role": "user", "content": "keep-me"}]
    recovered = [{"role": "assistant", "content": "compressed"}]
    primary_fence = CompressionCommitFence()
    primary_finished = threading.Event()
    attempts: list[tuple[str, CompressionCommitFence]] = []
    causes: list[tuple] = []
    timeouts: list[tuple] = []
    retry_fences: list[CompressionCommitFence] = []

    def primary_worker(fence: CompressionCommitFence):
        attempts.append(("primary", fence))
        assert fence.begin_commit()
        try:
            wait_until(lambda: fence.deadline_exceeded, timeout=_G3_HANDSHAKE, interval=0.002)
            # health: allow HX013 -- the admitted commit still running past the deadline is the behaviour under test
            time.sleep(hold_past_deadline)
            return original, "unchanged"
        finally:
            fence.finish_commit()
            primary_finished.set()

    def fallback_worker(fence: CompressionCommitFence):
        assert primary_finished.is_set(), "the retry overlapped the admitted primary commit"
        attempts.append(("fallback", fence))
        return recovered, "compressed-prompt"

    def new_fence() -> CompressionCommitFence:
        retry_fences.append(CompressionCommitFence())
        return retry_fences[-1]

    with session_auxiliary_scope({"compression": {"fallback_chain": []}}):
        msgs, prompt = run_compress_context_with_progress_timeout(
            worker=primary_worker, fallback_worker=fallback_worker, messages=original,
            system_prompt_fallback="degraded-prompt", idle_timeout_seconds=ceiling, total_ceiling_seconds=ceiling,
            request_exceeds_window=True, fence=primary_fence, new_fence=new_fence,
            on_timeout_cause=lambda *cause: causes.append(cause), on_timeout=lambda *args: timeouts.append(args),
        )

    assert msgs is recovered and prompt == "compressed-prompt"
    assert primary_finished.is_set()
    assert len(retry_fences) == 1 and retry_fences[0] is not primary_fence
    assert attempts == [("primary", primary_fence), ("fallback", retry_fences[0])]
    assert causes == [(True, False)]
    assert timeouts == []


# ============================================================================ 4. prompt-reading deadlines


class _G3Clock:
    """An explicit monotonic clock handed to the constructors that accept one. Its origin is the real
    ``time.monotonic()`` so code that also reads the real clock (the stream's host-deadline check, the loopback
    ``awake_seconds``) sees a consistent origin; ``advance`` adds simulated time on top. ``live=False`` freezes
    real time out entirely (pure arithmetic); ``live=True`` lets real time flow underneath (real calls)."""

    def __init__(self, live: bool = False) -> None:
        self.offset, self.live, self.origin = 0.0, live, time.monotonic()

    def __call__(self) -> float:
        return (time.monotonic() if self.live else self.origin) + self.offset

    def advance(self, seconds: float) -> None:
        self.offset += seconds


def _g3_progress_chunk(processed: int, time_ms: int | None = None, total: int = 150_000) -> ChatCompletionChunk:
    progress: dict[str, int] = {"total": total, "cache": 0, "processed": processed}
    if time_ms is not None:
        progress["time_ms"] = time_ms
    return ChatCompletionChunk.model_validate({
        "id": "chatcmpl-g3", "object": "chat.completion.chunk", "created": 0, "model": "local",
        "choices": [{"index": 0, "delta": {"content": None}, "finish_reason": None}], "prompt_progress": progress,
    })


def _g3_token_chunk(text: str) -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate({
        "id": "chatcmpl-g3", "object": "chat.completion.chunk", "created": 0, "model": "local",
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
    })


_G3_TICKS = st.lists(st.tuples(
    st.floats(0.0, 80.0, allow_nan=False),                     # wall time since the previous chunk
    st.one_of(st.none(), st.integers(-1, 12).map(lambda n: n * 10_000)),  # processed (None: malformed)
    st.one_of(st.none(), st.integers(0, 400).map(lambda n: n * 500)),     # server time_ms (cumulative)
), max_size=10)


@_G3_FAST
@given(ceiling=st.floats(5.0, 120.0, allow_nan=False), ticks=_G3_TICKS)
@example(ceiling=60.0, ticks=[(0.0, 0, None), (45.0, 40_000, None)])
@example(ceiling=60.0, ticks=[(30.0, 0, 0), (50.0, 20_000, 40_000)])
def test_g3_only_new_reading_earns_time_and_it_pushes_back_the_live_fence_deadline(ceiling, ticks):
    clock = _G3Clock()
    fence = CompressionCommitFence(total_ceiling_seconds=ceiling, monotonic=clock)
    start = clock()
    expected_deadline, seconds, processed, server_ms, mark = start + ceiling, 0.0, -1, 0, start
    with compression_deadline_scope(fence):
        reading = PromptReadingClock(start, clock)
        for wall_step, count, time_ms in ticks:
            clock.advance(wall_step)
            payload = {} if count is None else {"processed": count}
            if time_ms is not None:
                payload["time_ms"] = time_ms
            now = clock()
            wall, mark = now - mark, now
            fresh = count is not None and count > processed
            assert reading.tick(payload) is fresh
            if fresh:
                server = wall if time_ms is None else (time_ms - server_ms) / 1000
                processed, server_ms = count, server_ms if time_ms is None else time_ms
                spent = max(0.0, min(wall, server))
                assert spent <= wall + 1e-6, "a stretch never exceeds the wall time since the last chunk"
                seconds += spent
                if spent > 0 and now < expected_deadline:
                    expected_deadline += spent
            assert fence.deadline_monotonic == pytest.approx(expected_deadline, abs=1e-3)
            assert _current_aux_stream_deadline() == pytest.approx(expected_deadline, abs=1e-3)
    assert reading.seconds == pytest.approx(seconds, abs=1e-6)
    assert _current_aux_stream_deadline() is None, "the deadline is shared only inside the scope"


@_G3_FAST
@given(steps=st.lists(st.floats(0.5, 30.0, allow_nan=False), min_size=1, max_size=4))
def test_g3_the_reading_hook_hears_only_its_own_block(steps):
    clock, heard = _G3Clock(), []
    with prompt_reading_hook(heard.append):
        inside = PromptReadingClock(clock(), clock)
        inside.tick({"processed": 0})
        for i, step in enumerate(steps, start=1):
            clock.advance(step)
            inside.tick({"processed": i * 100})
    outside = PromptReadingClock(clock(), clock)
    outside.tick({"processed": 0})
    clock.advance(3.0)
    outside.tick({"processed": 100})
    assert heard == [0.0, *[pytest.approx(s, abs=1e-6) for s in steps]]


@_G3_FAST
@given(stuck_repeats=st.integers(1, 4), first_read=st.floats(1.0, 30.0, allow_nan=False))
def test_g3_progress_without_new_tokens_earns_no_time_and_the_limit_still_runs(stuck_repeats, first_read):
    clock, alive = _G3Clock(), []
    fence = CompressionCommitFence(total_ceiling_seconds=60, monotonic=clock)
    start = clock()
    with compression_deadline_scope(fence), aux_progress_hook(lambda: alive.append(1)):
        acc = _ChatStreamAccumulator(total_ceiling=60, host_deadline=_current_aux_stream_deadline, clock=clock)
        clock.advance(first_read)
        assert acc.feed(_g3_progress_chunk(5_000)) is False
        step = (60.0 - 1.0) / (stuck_repeats + 1)
        for _ in range(stuck_repeats):  # a server stuck at the same count
            clock.advance(step)
            acc.feed(_g3_progress_chunk(5_000))
        clock.advance(60.0)
        with pytest.raises(TimeoutError, match="timed out"):  # the generation limit still runs
            acc.feed(_g3_progress_chunk(5_000))
    assert alive == [1], "only the chunk that read new tokens counts as forward progress"
    assert fence.deadline_monotonic == pytest.approx(start + 60 + first_read, abs=1e-3)


@_G3_FAST
@given(batches=st.integers(2, 5), gap=st.floats(20.0, 59.0, allow_nan=False),
       generation=st.floats(1.0, 50.0, allow_nan=False))
def test_g3_a_stream_outlives_a_ceiling_shorter_than_its_prompt_reading_but_not_its_generation(batches, gap, generation):
    clock = _G3Clock()
    fence = CompressionCommitFence(total_ceiling_seconds=60, monotonic=clock)
    with compression_deadline_scope(fence):
        acc = _ChatStreamAccumulator(total_ceiling=60, host_deadline=_current_aux_stream_deadline, clock=clock)
        # Every batch reads more and lands before the (moving) deadline: batches * gap seconds of reading.
        for i in range(batches):
            clock.advance(gap)
            acc.feed(_g3_progress_chunk(i * 30_000))
        clock.advance(generation)
        assert acc.feed(_g3_token_chunk("summary")) is True
        assert not fence.deadline_exceeded
        clock.advance(60.0 - generation + 1.0)  # generation now exceeds the ceiling
        with pytest.raises(TimeoutError, match="timed out"):
            acc.feed(_g3_token_chunk(" more"))


@_G3_FAST
@given(ceiling=st.floats(1.0, 600.0, allow_nan=False), extend=st.floats(0.1, 300.0, allow_nan=False),
       state=st.sampled_from(["cancelled", "expired", "committing", "revoked"]))
def test_g3_a_closed_fence_stays_closed(ceiling, extend, state):
    clock = _G3Clock()
    fence = CompressionCommitFence(total_ceiling_seconds=ceiling, monotonic=clock)
    before = fence.deadline_monotonic
    assert fence.extend_deadline(0) is False and fence.extend_deadline(-1.0) is False
    if state == "cancelled":
        assert fence.try_cancel_before_commit() is True
        assert fence.extend_deadline(extend) is False
        assert fence.is_cancelled
    elif state == "revoked":
        fence.revoke_commit_admission()
        assert fence.extend_deadline(extend) is False
        assert fence.is_cancelled
    elif state == "expired":
        clock.advance(ceiling + 1.0)
        assert fence.is_cancelled
        assert fence.extend_deadline(extend) is False, "a chunk landing after the deadline cannot reopen it"
        assert fence.is_cancelled
    else:
        assert fence.begin_commit()
        assert fence.extend_deadline(extend) is False, "the commit owns the fence; nothing to extend"
        fence.finish_commit()
    assert fence.deadline_monotonic == pytest.approx(before, abs=1e-6)
    live = CompressionCommitFence(total_ceiling_seconds=ceiling, monotonic=clock)
    live_before = live.deadline_monotonic
    assert live.extend_deadline(extend) is True
    assert live.deadline_monotonic == pytest.approx(live_before + extend, abs=1e-6)


@_G3_FAST
@given(ceiling=st.floats(1.0, 600.0, allow_nan=False), extend=st.floats(0.0, 600.0, allow_nan=False),
       waited_before=st.floats(0.0, 50.0, allow_nan=False))
def test_g3_hosts_apply_the_moved_deadline(ceiling, extend, waited_before):
    clock = _G3Clock()
    wait_started = clock() - waited_before
    fence = CompressionCommitFence(total_ceiling_seconds=ceiling, monotonic=clock)
    assert effective_ceiling(fence, ceiling, wait_started) == pytest.approx(ceiling + waited_before, abs=1e-6)
    fence.extend_deadline(extend)
    expected = max(ceiling, fence.deadline_monotonic - wait_started)
    assert effective_ceiling(fence, ceiling, wait_started) == pytest.approx(expected, abs=1e-6)
    assert effective_ceiling(CompressionCommitFence(monotonic=clock), ceiling, wait_started) == ceiling


@settings(max_examples=2, deadline=None, phases=_G3_PHASES, suppress_health_check=[HealthCheck.too_slow])
@given(ceiling=st.sampled_from([0.2, 0.3]))
def test_g3_the_host_keeps_waiting_while_reading_moves_the_deadline(ceiling):
    fence = CompressionCommitFence(total_ceiling_seconds=ceiling)
    wait_started = time.monotonic()
    future: concurrent.futures.Future = concurrent.futures.Future()
    fence.extend_deadline(3 * ceiling)  # reading already pushed the deadline to 4x the ceiling
    fence.touch_progress()
    timer = threading.Timer(2 * ceiling, lambda: future.set_result(("summary", "")))
    timer.start()
    settled, result = _await_worker_within_budget(future, fence, idle=10.0, ceiling=ceiling, wait_started=wait_started)
    timer.join()
    assert settled and result == ("summary", "")
    assert time.monotonic() - wait_started >= 2 * ceiling - 0.01


@_G3_FAST
@given(host=st.sampled_from(["127.0.0.1", "localhost", "192.168.1.2", "example.com", "10.0.0.7"]),
       task=st.sampled_from(["compression", "title_generation", None]),
       suspended=st.floats(700.0, 7200.0, allow_nan=False))
def test_g3_only_loopback_compression_calls_pause_budgets_during_suspend(host, task, suspended):
    clock = _G3Clock(live=True)
    fence = CompressionCommitFence(total_ceiling_seconds=600, monotonic=clock)
    credited = task == "compression" and host in {"127.0.0.1", "localhost"}
    with compression_deadline_scope(fence), compression_call_clock(f"http://{host}:8080/v1", task, clock) as stream_clock:
        # The stream times prompt reading on the clock the call hands it.
        reading = PromptReadingClock(stream_clock(), stream_clock)
        reading.tick({"processed": 0})
        clock.advance(suspended)  # the fence clock moves while the machine's awake clock does not
        assert fence.deadline_exceeded is (not credited)
        assert fence.seconds_since_progress() == pytest.approx(0.0 if credited else suspended, abs=0.5)
        reading.tick({"processed": 1_000})  # a progress chunk lands right after the suspend
    after = fence.deadline_monotonic
    assert (after > clock()) is credited
    if credited:
        # Suspend is credited once, by the fence clock; the reading stretch over the same interval adds nothing.
        assert reading.seconds == pytest.approx(0.0, abs=0.5)
        assert after == pytest.approx(clock() + 600, abs=0.5)


def _g3_suspend_responder(clock: _G3Clock, suspended: float, text: str):
    def responder(_req: dict) -> Text:
        clock.advance(suspended)  # the laptop sleeps while the local server holds the request
        return Text(text, chunk_chars=5)

    return responder


@settings(max_examples=2, deadline=None, phases=_G3_PHASES,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(suspended=st.sampled_from([3600.0, 5000.0]))
def test_g3_a_loopback_summary_stream_keeps_its_budget_across_a_suspend(g3_llm, suspended):
    clock = _G3Clock(live=True)
    g3_llm.reset(aux=_g3_suspend_responder(clock, suspended, "firstlast"))
    fence = CompressionCommitFence(total_ceiling_seconds=600, monotonic=clock)
    client = OpenAI(base_url=g3_llm.base_url, api_key="sk-fake-e2e")
    with compression_deadline_scope(fence):
        response = _create_with_progress_once(
            client, {"model": "fake-model", "messages": [{"role": "user", "content": "summarize"}], "timeout": 300},
            task="compression", force_stream=True)
    assert response.choices[0].message.content == "firstlast"
    assert not fence.deadline_exceeded
    # Only the real time the call took counts against the budget; suspend is credited exactly once.
    assert fence.deadline_monotonic == pytest.approx(clock() + 600, abs=5.0)
    clock.advance(601)
    assert fence.deadline_exceeded


@pytest.mark.parametrize("route", ["retry", "fallback"])
@settings(max_examples=1, deadline=None, phases=_G3_PHASES,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(suspended=st.sampled_from([3610.0, 4800.0]))
def test_g3_async_compression_recovery_keeps_loopback_sleep_credit(g3_llm, route, suspended):
    clock = _G3Clock(live=True)
    g3_llm.reset(aux=_g3_suspend_responder(clock, suspended, "summary"))
    fence = CompressionCommitFence(total_ceiling_seconds=600, monotonic=clock)
    messages = [{"role": "user", "content": "summarize"}]

    async def run() -> Any:
        client = AsyncOpenAI(base_url=g3_llm.base_url, api_key="sk-fake-e2e")
        try:
            with (compression_deadline_scope(fence), aux_progress_hook(fence.touch_progress),
                  _relay_aux_call_scope((), {"task": "compression"})):
                if route == "retry":
                    return await _relay_async_completion(
                        client, {"model": "fake-model", "messages": messages, "timeout": 300}, provider="custom")
                return await _call_fallback_candidate_async(
                    client, "fake-model", "custom", task="compression", messages=messages, temperature=None,
                    max_tokens=None, tools=None, effective_timeout=300, effective_extra_body={},
                    reasoning_config=None, classify_as="custom")
        finally:
            await client.close()

    response = asyncio.run(run())
    assert response is not None and response.choices[0].message.content == "summary"
    assert not fence.deadline_exceeded
    assert fence.deadline_monotonic == pytest.approx(clock() + 600, abs=5.0)


# ============================================================================ 5. compression fast lane

_G3_DISABLED = ["none", "false", "disabled", False]
_G3_NOT_DISABLED = ["", None, "low", "high", True]


@_G3_FAST
@given(
    cfg_provider=st.sampled_from(["ollama", "custom", "auto", "", "OLLAMA"]),
    cfg_model=st.sampled_from(["qwen3:8b", "", "auto", "qwen3:14b"]),
    effort=st.sampled_from(_G3_DISABLED + _G3_NOT_DISABLED),
    actual_provider=st.sampled_from(["ollama", "custom", "openrouter", "fallback_chain[0](ollama)"]),
    actual_model=st.sampled_from(["qwen3:8b", "qwen3:14b", "server-selected-model", "QWEN3:8B"]),
    requested_model=st.sampled_from([None, "qwen3:14b", "qwen3:8b"]),
    with_cap=st.booleans(),
)
def test_g3_only_an_explicit_disabled_route_on_its_own_destination_is_certified(
    cfg_provider, cfg_model, effort, actual_provider, actual_model, requested_model, with_cap,
):
    config = {"provider": cfg_provider, "model": cfg_model, "reasoning_effort": effort}
    if with_cap:
        config["max_output_tokens"] = 1400
    lane = resolve_compression_fast_lane(actual_provider, actual_model, requested_model=requested_model,
                                         route_config=config)
    model = requested_model or cfg_model
    provider_norm = {"ollama": "custom", "fallback_chain[0](ollama)": "custom"}.get(
        actual_provider, actual_provider)
    explicit = cfg_provider.lower() not in {"", "auto"} and model.lower() not in {"", "auto"}
    destination = provider_norm == {"ollama": "custom"}.get(cfg_provider.lower(), cfg_provider.lower()) and (
        actual_model.lower() == model.lower())
    certified = explicit and destination and any(effort is d or effort == d for d in _G3_DISABLED if d is not False) \
        or (explicit and destination and effort is False)
    assert lane.certified_non_reasoning is certified
    assert lane.reasoning_config == ({"enabled": False, "effort": "none"} if certified else None)


@_G3_FAST
@given(provider=st.sampled_from(["ollama", "auto"]), model=st.sampled_from(["qwen3:8b", ""]),
       effort=st.sampled_from(_G3_DISABLED))
def test_g3_inherited_reasoning_control_is_preserved_without_enabling_a_cap(provider, model, effort):
    with session_auxiliary_scope({"compression": {"provider": provider, "model": model, "reasoning_effort": effort,
                                                  "max_output_tokens": 1400}}):
        assert _get_task_extra_body("compression")["reasoning"] == {"enabled": False}


def _g3_ollama_url(srv: FakeLLMServer) -> str:
    """The loopback server under an Ollama-signature host label, so the Ollama wire profile applies."""
    import socket

    try:
        socket.getaddrinfo("ollama.localhost", srv.port)
    except OSError:
        pytest.skip("this resolver does not map *.localhost to loopback")
    return f"http://ollama.localhost:{srv.port}/v1"


def _g3_wire(body: dict) -> dict:
    return {k: v for k, v in body.items() if k not in {"messages", "stream", "stream_options"}}


@settings(max_examples=3, deadline=None, phases=_G3_PHASES,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(effort=st.sampled_from(_G3_DISABLED), cap=st.sampled_from([1400, 900]))
def test_g3_a_certified_route_sends_the_native_disable_shape_without_a_token_cap(g3_llm, effort, cap):
    _g3_home(g3_llm)
    g3_llm.reset()
    url = _g3_ollama_url(g3_llm)
    cfg = {"provider": "ollama", "base_url": url, "model": "fake-model", "api_key": "sk-g3",
           "reasoning_effort": effort, "max_output_tokens": cap}
    with session_auxiliary_scope({"compression": cfg}):
        response = call_llm(task="compression", messages=[{"role": "user", "content": "summary request"}])
    assert response.choices[0].message.content
    (body,) = g3_llm.aux_requests()
    assert _g3_wire(body) == {"model": "fake-model", "reasoning_effort": "none", "think": False}


@settings(max_examples=4, deadline=None, phases=_G3_PHASES,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(effort=st.sampled_from([None, "", "low", "high"]), cap=st.sampled_from([1400, None]))
def test_g3_an_uncertified_primary_route_receives_no_fast_cap_or_disable(g3_llm, effort, cap):
    _g3_home(g3_llm)
    g3_llm.reset()
    cfg: dict[str, Any] = {"provider": "ollama", "base_url": _g3_ollama_url(g3_llm), "model": "fake-model",
                           "api_key": "sk-g3"}
    if effort is not None:
        cfg["reasoning_effort"] = effort
    if cap is not None:
        cfg["max_output_tokens"] = cap
    with session_auxiliary_scope({"compression": cfg}):
        call_llm(task="compression", messages=[{"role": "user", "content": "summary request"}])
    (body,) = g3_llm.aux_requests()
    assert "max_tokens" not in body and "max_completion_tokens" not in body
    assert "reasoning" not in body and "think" not in body
    assert body.get("reasoning_effort") in (None, effort or None)


@settings(max_examples=2, deadline=None, phases=_G3_PHASES,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(fallback_cap=st.sampled_from([900, 2000]))
def test_g3_fallback_reasoning_requires_independent_route_certification(g3_llm, fallback_cap):
    _g3_home(g3_llm)
    url = _g3_ollama_url(g3_llm)
    client = OpenAI(base_url=url, api_key="sk-g3")

    def request_for(entry: dict) -> dict:
        g3_llm.reset()
        cfg = {"provider": "ollama", "base_url": url, "model": "qwen3:8b", "reasoning_effort": "none",
               "max_output_tokens": 1400, "fallback_chain": [entry]}
        with session_auxiliary_scope({"compression": cfg}):
            response = _call_fallback_candidate_sync(
                client, "fake-model", "fallback_chain[0](ollama)", task="compression",
                messages=[{"role": "user", "content": "summary request"}], temperature=None, max_tokens=None,
                tools=None, effective_timeout=30, effective_extra_body={"reasoning": {"enabled": False, "effort": "none"}},
                reasoning_config=None)
        assert response is not None and response.choices[0].message.content
        (body,) = g3_llm.aux_requests()
        return _g3_wire(body)

    uncertified = request_for({"provider": "ollama", "model": "fake-model"})
    certified = request_for({"provider": "ollama", "model": "fake-model", "reasoning_effort": "none",
                             "max_output_tokens": fallback_cap})
    assert uncertified == {"model": "fake-model"}
    assert certified == {"model": "fake-model", "reasoning_effort": "none", "think": False}


@settings(max_examples=2, deadline=None, phases=_G3_PHASES,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(first_response_delay=st.sampled_from([0.05, 0.08]), protected=st.booleans())
def test_g3_compression_latency_stamps_are_ordered_and_count_the_delayed_first_response(
    g3_llm, first_response_delay, protected,
):
    _g3_home(g3_llm)
    hold, release = threading.Event(), threading.Event()
    lock, n = threading.Lock(), [0]

    def responder(_req: dict) -> Text:
        with lock:
            n[0] += 1
            first = n[0] == 1
        if first:  # the call holding the only permit
            hold.set()
            release.wait(_G3_HANDSHAKE)
        else:
            # health: allow HX013 -- a delayed first provider response is the latency under measurement
            time.sleep(first_response_delay)
        return Text("summary", chunk_chars=3)

    g3_llm.reset(aux=responder)
    cfg = {"compression": {"provider": "custom", "base_url": g3_llm.base_url, "model": "fake-model",
                           "api_key": "sk-g3", "max_concurrency": 1}}
    messages = [{"role": "user", "content": "summary request"}]
    holder_done = threading.Event()

    def holder() -> None:
        with session_auxiliary_scope(cfg):
            call_llm(task="compression", messages=messages)
        holder_done.set()

    threading.Thread(target=holder, daemon=True).start()
    assert hold.wait(_G3_HANDSHAKE)
    queued = 0.05
    threading.Timer(queued, release.set).start()
    timings: dict[str, int] = {}
    guard = aux_interrupt_protection(cancel_check=lambda: False) if protected else contextlib.nullcontext()
    with session_auxiliary_scope(cfg), guard:
        response = call_llm(task="compression", messages=messages, latency_info=timings)
    assert holder_done.wait(_G3_HANDSHAKE)

    assert response.choices[0].message.content == "summary"
    assert timings["queue_wait_ms"] >= queued * 1000 * 0.8
    assert 0 <= timings["provider_dispatch_ms"] <= timings["time_to_first_progress_ms"]
    assert timings["time_to_first_progress_ms"] >= first_response_delay * 1000 * 0.8
    assert timings["summary_generation_ms"] >= timings["time_to_first_progress_ms"]


@_G3_FAST
@given(notify=st.lists(st.sampled_from(["dispatch", "response"]), max_size=4), protected=st.booleans())
def test_g3_timing_hooks_reach_the_protected_provider_worker_thread(notify, protected):
    seen: list[tuple[str, bool]] = []
    owner = threading.get_ident()

    def callback(_kwargs: dict) -> str:
        for kind in notify:
            (_notify_aux_dispatch if kind == "dispatch" else _notify_aux_provider_response)()
        return f"ran-on-owner={threading.get_ident() == owner}"

    guard = aux_interrupt_protection(cancel_check=lambda: False) if protected else contextlib.nullcontext()
    with (
        _aux_thread_local_hook(_aux_dispatch, lambda: seen.append(("dispatch", True))),
        _aux_thread_local_hook(_aux_provider_response, lambda: seen.append(("response", True))),
        guard,
    ):
        result = _run_protected_sync_provider_call(callback, {})

    assert result == f"ran-on-owner={not protected}", "protection moves the call onto a worker thread"
    assert [kind for kind, _ in seen] == notify


# ====================================================================================================
# Section: SQLite lock refresh, compaction writer work, kanban compact board
# ====================================================================================================

_G4_SLOW = settings(deadline=None, phases=(Phase.explicit, Phase.reuse, Phase.generate))


@contextmanager
def _g4_scratch() -> Iterator[Path]:
    """A fresh directory under the test's isolated HERMES_HOME."""
    root = get_hermes_home() / "g4-scratch"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        yield Path(tmp)


# ══ (a) compression-lock refresh ═══════════════════════════════════════════════════════════════════════════════

_G4_HOLDERS = ("holder-a", "holder-b", "holder-c")
_G4_SESSIONS = ("s1", "s2")
_G4_LIVE_TTL = 3600.0  # cannot lapse while a machine runs
_G4_TTLS = (-30.0, -0.5, 30.0, _G4_LIVE_TTL)  # negative: a lease that already lapsed when it was written


class _G4LockMachine(RuleBasedStateMachine):
    """Model: per session, ``None`` or ``(holder, expires_at, live)``; the real row must always equal it."""

    def __init__(self) -> None:
        super().__init__()
        self._tmp = tempfile.TemporaryDirectory(dir=_g4_lock_root())
        scope = _g4_profile_scope(f"g4-{uuid.uuid4().hex[:8]}")
        path = Path(self._tmp.name) / "profiles" / scope.name / "state.db"
        path.parent.mkdir(parents=True)
        self._backend = SQLiteBackend({scope.hermes_home_key: path})
        self._store = self._backend.open(scope)
        self._db = self._store.holder()
        for sid in _G4_SESSIONS:
            create_session(self._db, sid, "cli")
        self._model: dict[str, Optional[tuple[str, float, bool]]] = {sid: None for sid in _G4_SESSIONS}
        self.reclaimed_then_refused = 0

    def teardown(self) -> None:
        try:
            self._backend.close()
            _g4_registry.close_all()
        finally:
            self._tmp.cleanup()

    def _row(self, sid: str) -> Optional[tuple[str, float]]:
        row = self._db._conn.execute(
            "SELECT holder, expires_at FROM compression_locks WHERE session_id = ?", (sid,)).fetchone()
        return None if row is None else (row[0], float(row[1]))

    def _timed(self, fn):
        before = time.time()
        result = fn()
        return result, before, time.time()

    def _expect_new_expiry(self, sid: str, holder: str, ttl: float, before: float, after: float) -> None:
        row = self._row(sid)
        assert row is not None and row[0] == holder
        assert before + ttl - 1e-6 <= row[1] <= after + ttl + 1e-6, (row, before + ttl, after + ttl)
        self._model[sid] = (holder, row[1], ttl > 0)

    @rule(sid=st.sampled_from(_G4_SESSIONS), holder=st.sampled_from(_G4_HOLDERS), ttl=st.sampled_from(_G4_TTLS))
    def acquire(self, sid: str, holder: str, ttl: float) -> None:
        current = self._model[sid]
        acquired, before, after = self._timed(lambda: self._store.coordination.try_acquire_compression_lock(
            session_id=sid, holder=holder, ttl_seconds=ttl))
        if current is None or not current[2]:
            # Free, or a lapsed lease: anyone takes it, with a fresh expiry.
            assert acquired is True
            self._expect_new_expiry(sid, holder, ttl, before, after)
        elif current[0] == holder:
            # The live owner asking again: still its lock, expiry untouched.
            assert acquired is True
            assert self._row(sid) == (holder, current[1])
        else:
            # A live lease is never taken by another holder.
            assert acquired is False
            assert self._row(sid) == (current[0], current[1])

    @rule(sid=st.sampled_from(_G4_SESSIONS), holder=st.sampled_from(_G4_HOLDERS), ttl=st.sampled_from(_G4_TTLS))
    def refresh(self, sid: str, holder: str, ttl: float) -> None:
        current = self._model[sid]
        refreshed, before, after = self._timed(lambda: self._store.coordination.refresh_compression_lock(
            session_id=sid, holder=holder, ttl_seconds=ttl))
        if current is not None and current[0] == holder:
            # Ownership is the holder column alone: even a lapsed, unclaimed lease is revived by its owner.
            assert refreshed is True
            self._expect_new_expiry(sid, holder, ttl, before, after)
        else:
            assert refreshed is False
            assert self._row(sid) == (None if current is None else (current[0], current[1]))

    @rule(sid=st.sampled_from(_G4_SESSIONS), holder=st.sampled_from(_G4_HOLDERS))
    def release(self, sid: str, holder: str) -> None:
        current = self._model[sid]
        self._store.coordination.release_compression_lock(session_id=sid, holder=holder)
        if current is not None and current[0] == holder:
            self._model[sid] = None
        assert self._row(sid) == (None if self._model[sid] is None else self._model[sid][:2])

    @rule(sid=st.sampled_from(_G4_SESSIONS), old=st.sampled_from(_G4_HOLDERS), new=st.sampled_from(_G4_HOLDERS))
    def reclaim_then_late_refresh(self, sid: str, old: str, new: str) -> None:
        """The lapse -> reclaim -> late refresh sequence, end to end: the reclaimed holder cannot take it back."""
        if old == new:
            return
        self.release(sid, self._model[sid][0] if self._model[sid] else old)
        self.acquire(sid, old, -5.0)
        self.acquire(sid, new, _G4_LIVE_TTL)
        self.refresh(sid, old, _G4_LIVE_TTL)
        assert self._row(sid)[0] == new
        self.reclaimed_then_refused += 1

    @invariant()
    def holder_column_matches_model(self) -> None:
        for sid in _G4_SESSIONS:
            expected = self._model[sid]
            assert self._row(sid) == (None if expected is None else expected[:2])
            # The read API reports only a lease that has not lapsed.
            live_holder = self._store.coordination.get_compression_lock_holder(session_id=sid)
            assert live_holder == (expected[0] if expected is not None and expected[2] else None)


def _g4_lock_root() -> Path:
    root = get_hermes_home() / "g4-locks"
    root.mkdir(parents=True, exist_ok=True)
    return root


def test_g4_compression_lock_refresh_follows_the_holder_model() -> None:
    """Only the holder refreshes (and extends) its lease; a lapsed lease is reclaimable; a reclaimed holder's
    refresh fails and leaves the new holder in the row."""
    run_state_machine_as_test(_G4LockMachine, settings=settings(
        _G4_SLOW, max_examples=10, stateful_step_count=10))


def test_g4_compression_lock_refresh_gives_up_when_writer_is_busy() -> None:
    """A best-effort lease refresh must not wait for the default 20s writer patience."""
    machine = _G4LockMachine()
    try:
        machine.acquire("s1", "holder-a", _G4_LIVE_TTL)
        assert machine._db._lock.acquire(blocking=False)
        try:
            started = time.monotonic()
            refreshed = machine._store.coordination.refresh_compression_lock(
                session_id="s1", holder="holder-a", ttl_seconds=_G4_LIVE_TTL)
            elapsed = time.monotonic() - started
            assert refreshed is False
            assert elapsed < 1.0
        finally:
            machine._db._lock.release()
    finally:
        machine.teardown()


def test_g4_compression_lock_pinned_legacy_sequences() -> None:
    """The two legacy timelines, pinned: refresh extends the holder's expiry, a non-holder's refresh fails,
    a lapsed lease goes to holder-b, and holder-a's late refresh cannot resurrect it."""
    machine = _G4LockMachine()
    try:
        machine.acquire("s1", "holder-a", 10.0)
        first = machine._row("s1")[1]
        machine.refresh("s1", "holder-a", 20.0)
        assert machine._row("s1")[1] > first
        machine.refresh("s1", "holder-b", 10.0)
        machine.refresh("s1", "holder-a", -1.0)  # holder-a's lease lapses
        machine.acquire("s1", "holder-b", 10.0)  # holder-b reclaims it
        machine.refresh("s1", "holder-a", 10.0)  # the late refresh is refused
        assert machine._row("s1")[0] == "holder-b"
        machine.holder_column_matches_model()
    finally:
        machine.teardown()


# ══ (b) compaction writer work (#173523) ══════════════════════════════════════════════════════════════════════

_G4_SUMMARY = {"role": "user", "content": "[CONTEXT COMPACTION — REFERENCE ONLY] s", "_compressed_summary": True}
_G4_SELECT_COLUMNS = re.compile(r"^\s*SELECT\s+(.*?)\s+FROM\s+messages\b(.*)$", re.DOTALL | re.IGNORECASE)
_G4_ID_LIST = re.compile(r"\bid IN \(([\d,\s]+)\)")
_G4_UID_LIST = re.compile(r"message_uid IN \((?:SELECT value FROM json_each\('(\[.*?\])'\)|([^)]*))\)", re.DOTALL)


def _g4_turns(start: int, count: int, contents: Optional[list[str]] = None, stamp=None) -> list[dict[str, Any]]:
    return [{"role": "assistant" if i % 2 else "user",
             "content": contents[i - start] if contents else f"message {i}",
             "timestamp": stamp if stamp is not None else 1727000000.0 + i}
            for i in range(start, start + count)]


def _g4_compact(db: StoreHolder, sid: str, tail: int) -> None:
    live = _g4_messages.get_messages_as_conversation(db, sid)
    _g4_messages.archive_and_compact(db, sid, [dict(_G4_SUMMARY), *live[len(live) - tail:]], tail_count=tail,
                                     watermark=_g4_messages.get_active_message_watermark(db, sid))


def _g4_body_reads(statements: list[str]) -> float:
    """Message rows whose body the writer read while it held the write lock (inf: a scan not bounded by ids)."""
    inside, rows = False, 0.0
    for sql in statements:
        head = sql.lstrip().upper()
        if head.startswith("BEGIN"):
            inside = True
            continue
        if head.startswith(("COMMIT", "ROLLBACK")):
            inside = False
            continue
        match = _G4_SELECT_COLUMNS.match(sql)
        if not inside or match is None:
            continue
        columns, rest = match.group(1), match.group(2)
        if "content" not in columns and columns.strip() != "*":
            continue
        ids = _G4_ID_LIST.search(rest)
        uids = _G4_UID_LIST.search(rest)
        if ids:
            rows += len([part for part in ids.group(1).split(",") if part.strip()])
        elif uids:
            rows += len(json.loads(uids.group(1))) if uids.group(1) else len(uids.group(2).split(","))
        else:
            rows = float("inf")
    return rows


def _g4_traced_compact(db: StoreHolder, sid: str, tail: int) -> float:
    statements: list[str] = []
    db._conn.set_trace_callback(statements.append)
    try:
        _g4_compact(db, sid, tail)
    finally:
        db._conn.set_trace_callback(None)
    assert any(s.lstrip().upper().startswith("BEGIN") for s in statements)  # the write ran on this connection
    return _g4_body_reads(statements)


@pytest.mark.requires_wal
@settings(_G4_SLOW, max_examples=5)
@example(archived=1200, fresh=6, tail=4)
@example(archived=41, fresh=5, tail=0)
@given(archived=st.integers(41, 1500), fresh=st.integers(5, 9), tail=st.integers(0, 4))
def test_g4_writer_body_reads_do_not_grow_with_the_archive(archived: int, fresh: int, tail: int) -> None:
    with _g4_scratch() as tmp, StoreHolder(tmp / "state.db") as db:
        work = []
        for sid, size in (("short", 40), ("long", archived)):
            create_session(db, sid, source="desktop")
            _g4_messages.append_messages_batch(db, sid, _g4_turns(0, size))
            _g4_compact(db, sid, 0)
            _g4_messages.append_messages_batch(db, sid, _g4_turns(size, fresh))
            work.append(_g4_traced_compact(db, sid, tail))
        assert work[0] != float("inf"), "the compaction walked the whole chat under the writer"
        assert work[1] == work[0], work


@pytest.mark.requires_wal
@settings(_G4_SLOW, max_examples=5)
@example(batch=10, tail=5, cycles=12)
@given(batch=st.integers(4, 12), tail=st.integers(1, 4), cycles=st.integers(5, 10))
def test_g4_writer_body_reads_do_not_grow_with_every_carried_tail(batch: int, tail: int, cycles: int) -> None:
    """Each compaction carries a tail and leaves a summary behind; neither may be read again by the next ones."""
    with _g4_scratch() as tmp, StoreHolder(tmp / "state.db") as db:
        create_session(db, "chat", source="desktop")
        work = []
        for cycle in range(cycles):
            _g4_messages.append_messages_batch(db, "chat", _g4_turns(cycle * batch, batch))
            work.append(_g4_traced_compact(db, "chat", tail))
        assert work[1] != float("inf"), work
        assert all(w == work[1] for w in work[1:]), work


class _G4Rollback(Exception):
    pass


_G4_SHOWN_SQL = "SELECT id, display_order, display_identity FROM messages WHERE active = 1 OR compacted = 1"
_G4_DISTURB_SQL = (
    "UPDATE messages SET (role, content, timestamp) = (SELECT role, content, timestamp FROM messages WHERE id = ?) "
    "WHERE id = ?",
    "UPDATE messages SET active = 0, compacted = 0 WHERE id = ?",
    "UPDATE messages SET active = 0, compacted = 1 WHERE id = ?",
)
_G4_SLOT_COLUMNS = ("display_order", "display_identity", "message_uid")

_g4_pick = st.integers(0, 10_000)
_g4_step = st.fixed_dictionaries({
    "contents": st.lists(st.sampled_from(["go", "ok", "long " * 700]), min_size=2, max_size=6),
    "compact": st.one_of(st.none(), st.integers(0, 4)),
    # (column, target row, source row or None for NULL): a foreign slot or key, a shared or missing uid.
    "breaks": st.lists(st.tuples(st.sampled_from(_G4_SLOT_COLUMNS), _g4_pick, st.one_of(st.none(), _g4_pick)),
                       min_size=1, max_size=3),
    # What another writer can do between the key check and the write: edit, take back or archive shown rows.
    "disturb": st.lists(st.tuples(st.integers(0, 2), _g4_pick, _g4_pick), max_size=3),
})


def _g4_break(conn, breaks) -> None:
    ids = [row[0] for row in conn.execute("SELECT id FROM messages ORDER BY id")]
    for column, target, source in breaks:
        value_sql = "NULL" if source is None else f"(SELECT {column} FROM messages WHERE id = {ids[source % len(ids)]})"
        conn.execute(f"UPDATE messages SET {column} = {value_sql} WHERE id = ?", (ids[target % len(ids)],))


def _g4_disturb(conn, disturb) -> None:
    ids = [row[0] for row in conn.execute("SELECT id FROM messages WHERE active = 1 OR compacted = 1 ORDER BY id")]
    if not ids:
        return
    for kind, row, other in disturb:
        params = (ids[other % len(ids)], ids[row % len(ids)]) if kind == 0 else (ids[row % len(ids)],)
        conn.execute(_G4_DISTURB_SQL[kind], params)


def _g4_rolled_back_reconcile(db: StoreHolder, disturb, checked) -> tuple[list[tuple], list[tuple], list[tuple]]:
    """(shown rows before, after the reconcile, after a second whole-chat reconcile), all rolled back."""
    out: list[list[tuple]] = []

    def write(conn):
        _g4_disturb(conn, disturb)
        out.append([tuple(row) for row in conn.execute(_G4_SHOWN_SQL)])
        reconcile_display_orders(db, conn, "s", checked)
        out.append([tuple(row) for row in conn.execute(_G4_SHOWN_SQL)])
        reconcile_display_orders(db, conn, "s", None)
        out.append([tuple(row) for row in conn.execute(_G4_SHOWN_SQL)])
        raise _G4Rollback

    try:
        db._execute_write(write)
    except _G4Rollback:
        pass
    return out[0], out[1], out[2]


_G4_REPAIR_STEPS = [
    {"contents": ["go", "ok", "go", "ok"], "compact": None, "breaks": [], "disturb": []},
    {"contents": ["ok", "go", "long " * 700], "compact": 2,
     "breaks": [("display_order", 1, None), ("display_identity", 2, 0), ("message_uid", 3, 1)], "disturb": [(0, 1, 2)]},
    {"contents": ["go", "go"], "compact": 0, "breaks": [("display_order", 0, 5), ("display_identity", 4, None)],
     "disturb": [(1, 0, 0), (2, 3, 0)]},
]


@pytest.mark.requires_wal
@settings(_G4_SLOW, max_examples=12)
@example(steps=_G4_REPAIR_STEPS)
@given(steps=st.lists(_g4_step, min_size=3, max_size=6))
def test_g4_a_checked_write_leaves_the_same_rows_as_a_walk_of_the_whole_chat(steps) -> None:
    moved = 0
    with _g4_scratch() as tmp, StoreHolder(tmp / "state.db") as db:
        create_session(db, "s", source="desktop")
        start = 0
        for index, step in enumerate(steps):
            contents = step["contents"]
            _g4_messages.append_messages_batch(
                db, "s", _g4_turns(start, len(contents), contents, stamp=1727000000.0 + index // 2))
            start += len(contents)
            if step["compact"] is not None:
                _g4_compact(db, "s", step["compact"])
            db._execute_write(lambda conn, breaks=step["breaks"]: _g4_break(conn, breaks))
            check = check_display_keys(db, "s")
            assert check is not None  # a WAL store with keyed rows: the write gets the check
            before, walked, _ = _g4_rolled_back_reconcile(db, step["disturb"], None)
            before_checked, checked, fixpoint = _g4_rolled_back_reconcile(db, step["disturb"], check)
            assert before_checked == before
            assert checked == walked, index
            assert fixpoint == checked, index  # nothing the checked write left behind needs a whole-chat repair
            assert all(order is not None and identity is not None for _id, order, identity in checked)
            if any(order is None or identity is None for _id, order, identity in before):
                assert checked != before  # a missing slot or key is really repaired
            moved += checked != before
    event(f"steps with slots repaired: {min(moved, 3)}+")


# ══ (c) kanban compact board ══════════════════════════════════════════════════════════════════════════════════

_G4_BOARD = "/api/plugins/kanban/board"
_G4_DRAWN = ("title", "status", "assignee", "priority", "tenant", "created_at", "started_at", "last_heartbeat_at",
             "block_kind", "comment_count", "progress", "warnings", "current_run_started_at", "latest_summary")
_G4_PLUGIN = Path(__file__).resolve().parents[3] / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
_G4_PLUGIN_MODULE = "hermes_dashboard_plugin_g4_kanban_compact"


@pytest.fixture(scope="module")
def g4_kanban_router():
    """The kanban plugin's router, imported with the dashboard's own in-process loader."""
    module = import_user_code(_G4_PLUGIN, _G4_PLUGIN_MODULE)
    assert module is not None
    try:
        yield module.router
    finally:
        sys.modules.pop(_G4_PLUGIN_MODULE, None)


_g4_word = st.text(alphabet="abcdefghij klmnop", min_size=1, max_size=24).map(str.strip).filter(bool)
_g4_task = st.fixed_dictionaries({
    "title": _g4_word,
    "body": st.one_of(st.just(""), _g4_word, _g4_word.map(lambda w: w + " " + "x" * 5_000)),
    "priority": st.integers(0, 3),
    "tenant": st.sampled_from([None, "acme", "zeta"]),
    "assignee": st.sampled_from([None, "alice"]),
    "parent": st.one_of(st.none(), st.integers(0, 10)),
    "done": st.one_of(st.none(), st.tuples(_g4_word, st.one_of(st.none(), _g4_word),
                                           st.sampled_from(["", "x" * 5_000]))),
    "comments": st.integers(0, 2),
})


def _g4_cards(board: dict) -> dict[str, dict]:
    return {t["id"]: t for col in board["columns"] for t in col["tasks"]}


def _g4_order(board: dict) -> list:
    return [(col["name"], [t["id"] for t in col["tasks"]]) for col in board["columns"]]


def _g4_without_clock(board: dict) -> dict:
    """The board minus what is read off the wall clock per request (``now`` and each card's derived ``age``)."""
    columns = [{**col, "tasks": [{k: v for k, v in t.items() if k != "age"} for t in col["tasks"]]}
               for col in board["columns"]]
    return {**{k: v for k, v in board.items() if k != "now"}, "columns": columns}


_G4_LONG = "the start of a description " + "x" * 5_000
_G4_LEGACY_TASKS = [
    {"title": "parent", "body": _G4_LONG, "priority": 2, "tenant": "acme", "assignee": None, "parent": None,
     "done": None, "comments": 1},
    {"title": "child", "body": _G4_LONG, "priority": 0, "tenant": None, "assignee": None, "parent": 0, "done": None,
     "comments": 0},
    {"title": "first", "body": _G4_LONG, "priority": 0, "tenant": None, "assignee": None, "parent": None,
     "done": (_G4_LONG, _G4_LONG, ""), "comments": 0},
    {"title": "second", "body": _G4_LONG, "priority": 0, "tenant": None, "assignee": None, "parent": None,
     "done": (_G4_LONG, _G4_LONG, ""), "comments": 0},
]


@settings(_G4_SLOW, max_examples=8)
@example(tasks=_G4_LEGACY_TASKS)
@given(tasks=st.lists(_g4_task, min_size=1, max_size=6))
def test_g4_compact_board_draws_the_same_cards_from_far_less(g4_kanban_router, tasks) -> None:
    with _g4_scratch() as tmp, pytest.MonkeyPatch.context() as env:
        env.setenv("HERMES_KANBAN_HOME", str(tmp))  # the board, its db and its files: fresh per example
        _g4_kb.init_db()
        app = FastAPI()
        app.include_router(g4_kanban_router, prefix="/api/plugins/kanban")
        client = TestClient(app)
        ids: list[str] = []
        for spec in tasks:
            payload = {k: spec[k] for k in ("title", "body", "priority", "tenant", "assignee") if spec[k] is not None}
            if spec["parent"] is not None and ids:
                parent = spec["parent"] % len(ids)
                # A card is completed only after its parents (the API answers 409 otherwise).
                if spec["done"] is None or tasks[parent]["done"] is not None:
                    payload["parents"] = [ids[parent]]
            reply = client.post("/api/plugins/kanban/tasks", json=payload)
            assert reply.status_code == 200, reply.text
            task_id = reply.json()["task"]["id"]
            ids.append(task_id)
            if spec["done"] is not None:
                result, summary, padding = spec["done"]
                patch = {"status": "done", "result": result + padding,
                         **({"summary": summary + padding} if summary else {})}
                reply = client.patch(f"/api/plugins/kanban/tasks/{task_id}", json=patch)
                assert reply.status_code == 200, reply.text
            for n in range(spec["comments"]):
                assert client.post(f"/api/plugins/kanban/tasks/{task_id}/comments",
                                   json={"body": f"hello {n}"}).status_code == 200

        full = client.get(_G4_BOARD)
        compact = client.get(_G4_BOARD, params={"cards": "compact"})
        unknown = client.get(_G4_BOARD, params={"cards": "later"})
        assert full.status_code == compact.status_code == unknown.status_code == 200
        full_board, small_board = full.json(), compact.json()

        # The old answer is untouched for a caller that does not ask, or asks for something unknown.
        assert "cards" not in full_board
        assert _g4_without_clock(unknown.json()) == _g4_without_clock(full_board)
        bodies = {t["id"]: t["body"] for t in _g4_cards(full_board).values()}
        assert sorted(bodies) == sorted(ids)
        for spec, task_id in zip(tasks, ids):
            assert bodies[task_id] == spec["body"]

        # Same columns, same cards, same order.
        assert small_board["cards"] == "compact"
        assert _g4_order(small_board) == _g4_order(full_board)
        if all(len(spec["body"]) >= 5_000 for spec in tasks):
            assert len(compact.content) * 5 < len(full.content)

        # Every drawn value agrees; an absent field is one the full card has empty.
        small = _g4_cards(small_board)
        for task_id, card in _g4_cards(full_board).items():
            for field in _G4_DRAWN:
                assert (small[task_id].get(field) or None) == (card.get(field) or None), field
            assert sum(small[task_id].get("link_counts", {}).values()) == sum(card["link_counts"].values())
            shown = card["latest_summary"] or card["body"] or ""
            drawn = small[task_id].get("latest_summary") or small[task_id].get("body") or ""
            assert shown.startswith(drawn)
            assert bool(drawn) == bool(shown)
