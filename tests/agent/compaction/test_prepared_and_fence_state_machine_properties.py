"""Zero-mock state machines for prepared compaction, the commit fence and concurrent compaction attempts.

Everything here runs the shipped code: a real ``AIAgent`` (pointed at a closed loopback port, nothing is sent),
its real ``ContextCompressor`` and ``PreparedCompaction``, real ``CompressionCommitFence`` objects, the real
``_compress_context`` host wrapper and a real SQLite store. No ``unittest.mock``, no ``patch``.

Two network boundaries are stood in for. The summary model: ``_call_summary_llm`` on the agent's own compressor
instance is replaced by a deterministic summarizer. On the background ``compaction-prepare`` thread it can be
held on a gate, and it ends a cancelled stream with ``AuxiliaryExplicitCancellation`` exactly as the aux client
does, so running, finished, cancelled and overtaken passes are all reachable. The main model: a loopback
OpenAI-compatible HTTP server answering scripted statuses (a 413, then a reply) for the lock-defer properties.

Machines and properties:

* ``PreparedLifecycle``: passes start only in the band and only when nothing is held (one summary per
  compaction); a held summary or running pass splices only while its window still matches the live transcript
  and session, so a matching compaction makes no summary call of its own and a stale one summarises inline;
  fresh-summary requests (focus, ``here``, overflow recovery, memory context) never splice; session boundaries
  drop everything; a pass never touches the live transcript.
* ``Deferral``: ``defer_for_running_prepared`` joins only a running, matching pass, never on a provider
  overflow, an unknown output cap or another session; the guard it arms outlives the pass for the current retry
  cycle.
* ``CommitFence``: cancellation wins before ``begin_commit`` or waits for an admitted commit; revocation refuses
  future commits; the holder-qualified lock release runs once cancellation won.
* ``FenceRegistration``: overlapping ``_compress_context`` attempts finishing in any order leave the slot that
  ``hard_interrupt()`` reads on the newest live attempt's fence, and absent when none is live.
* ``owner identity``: a resumed child's effect fence is owned by its parent's compression-chain root, whichever
  segment resumes it; a branch or another conversation is refused.
* ``lock defer``: a provider overflow whose compaction loses the real per-session SQLite lock to another holder
  waits for that holder without summarising; when it lets go the same turn compacts, answers and releases the
  lock. A holder that outlasts the wait ends the turn as a soft ``compression_deferred`` (never
  ``compression_exhausted``, which resets the session) that spends no attempt.

Rare orderings are pinned as fixed schedules played through the same machines (``_run_schedule``).
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from unittest import mock
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings, strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)

from agent.compaction.modes import prepared as pc

MACHINE_SETTINGS = settings(
    max_examples=25, stateful_step_count=16, deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
    phases=(Phase.explicit, Phase.reuse, Phase.generate),
)
_ROW = 1200  # characters per transcript row: 30 rows sit near a 20K-token trigger
_THRESHOLD = 20_000
_BAND_TOKENS = 19_500


# --- the real agent and its summary-model boundary --------------------------------------------------------------


def _home() -> Path:
    """The per-test ``HERMES_HOME`` the suite's conftest isolates."""
    return Path(os.environ["HERMES_HOME"])


def _real_agent(home: Path) -> Any:
    """A real ``AIAgent`` with prepared compaction on, pointed at a closed loopback port."""
    (home / "config.yaml").write_text("compression:\n  enabled: true\n  prepare_ahead: true\n", encoding="utf-8")
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key-1234567890", base_url="http://127.0.0.1:9/v1", model="test-model", quiet_mode=True,
        skip_context_files=True, skip_memory=True, enabled_toolsets=[],
    )
    agent.save_trajectories = False
    return agent


class SummaryModel:
    """The summary model behind ``_call_summary_llm``: records which thread called, optionally holds the
    background pass on ``gate`` and closes a cancelled stream as the aux client does."""

    def __init__(self) -> None:
        self.calls: list[str] = []  # "pass" (compaction-prepare thread) or "inline"
        self.gate: threading.Event | None = None
        self._lock = threading.Lock()

    def __call__(self, messages: Any, prompt_started_at: float, data_use: Any = frozenset()) -> str:
        from agent.auxiliary_client import AuxiliaryExplicitCancellation, _aux_interrupt_cancel_requested

        on_pass = threading.current_thread().name == "compaction-prepare"
        gate = self.gate
        if on_pass and gate is not None:
            while not gate.wait(0.01):
                if _aux_interrupt_cancel_requested():
                    raise AuxiliaryExplicitCancellation()
        with self._lock:
            self.calls.append("pass" if on_pass else "inline")
            number = len(self.calls)
        return f"## Goal\nContinue.\n## Progress\nSummary {number} ({'pass' if on_pass else 'inline'})."

    def count(self, kind: str) -> int:
        with self._lock:
            return self.calls.count(kind)


def _wire(agent: Any) -> SummaryModel:
    cc = agent.context_compressor
    assert isinstance(cc.prepared_compaction, pc.PreparedCompaction)
    cc.context_length, cc.threshold_tokens, cc.tail_token_budget = 40_960, _THRESHOLD, 2_500
    cc.protect_first_n, cc.protect_last_n = 3, 5
    cc._session_id = agent.session_id
    model = SummaryModel()
    cc._call_summary_llm = model  # the single network boundary, on this one real instance
    return model


def _rows(n: int, tag: str) -> list[dict[str, Any]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"{tag}{i} " + "z" * _ROW} for i in range(n)]


def _held(state: pc.PreparedCompaction) -> Any:
    with state._lock:
        return state._entry or (state._pending.window if state._pending is not None else None)


def _usage(cc: Any, tokens: int) -> None:
    """The host reports a real reply's usage: this clears the post-compaction wait for real usage."""
    cc.update_from_response({"prompt_tokens": tokens, "completion_tokens": 50, "total_tokens": tokens + 50})


@contextlib.contextmanager
def _released_once_waited(pending: Any, gate: threading.Event | None) -> Any:
    """While the body runs, release a held pass the moment a compaction starts waiting on it (a wait the model
    did not expect then ends in a splice the assertions see, instead of running out the aux timeout)."""
    stop = threading.Event()

    def release() -> None:
        while not stop.wait(0.01):
            if pending is not None and gate is not None and pending.on_progress is not None:
                gate.set()
                return

    thread = threading.Thread(target=release, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(10)


# --- PreparedLifecycle ------------------------------------------------------------------------------------------


class PreparedLifecycle(RuleBasedStateMachine):
    """Model: ``held`` is None, ``"running"`` (pass gated) or ``"done"``; ``valid`` says whether the held window
    still matches the live transcript and session."""

    INVARIANTS = ("never_a_summary_and_a_pass_at_once", "at_most_one_pass_runs",
                  "a_pass_never_touches_the_live_transcript")

    def __init__(self) -> None:
        super().__init__()
        self.agent = _real_agent(_home())
        self.model = _wire(self.agent)
        self.cc = self.agent.context_compressor
        self.state: pc.PreparedCompaction = self.cc.prepared_compaction
        self.live: list[dict[str, Any]] = [{"role": "system", "content": "sys"}, *_rows(30, "m")]
        self.snapshot = copy.deepcopy(self.live)
        self.held: str | None = None
        self.valid = True
        self.stopped = False  # a memory provider supplied context: no more passes for this agent, also after a reset
        self.threads: list[threading.Thread] = []
        self.fired: set[str] = set()
        self.grown = 0

    def teardown(self) -> None:
        if self.model.gate is not None:
            self.model.gate.set()
        for thread in self.threads:
            thread.join(10)
        self.agent.close()
        _COVERAGE.update(self.fired)

    # -- rules

    @rule(gated=st.booleans(), origin=st.sampled_from(["tool-batch", "turn-end"]))
    def prepare(self, gated: bool, origin: str) -> None:
        _usage(self.cc, _BAND_TOKENS)
        if self.held is None:  # never swap the gate a running pass is held on
            self.model.gate = threading.Event() if gated else None
        before = self.model.count("pass")
        thread = pc.maybe_prepare(self.agent, self.live, origin=origin)
        if self.held is not None or self.stopped:
            assert thread is None, "a held summary or a stopped state starts no further pass"
            assert self.model.count("pass") == before
            self.fired.add("prepare-refused")
            return
        assert thread is not None, "nothing held, in the band: a pass starts"
        self.threads.append(thread)
        if gated:
            self.held = "running"
        else:
            thread.join(10)
            assert self.state._entry is not None, "the finished pass published its summary"
            self.held = "done"
            self.fired.add("prepare-done")
        self.valid = True
        self.fired.add("prepare-started")

    @precondition(lambda self: self.held == "running")
    @rule()
    def finish_pass(self) -> None:
        assert self.model.gate is not None
        self.model.gate.set()
        self.threads[-1].join(10)
        assert self.state._pending is None and self.state._entry is not None
        self.held = "done"
        self.fired.add("finish-pass")

    @rule(n=st.integers(1, 6))
    def grow(self, n: int) -> None:
        self.grown += 1
        self.live.extend(_rows(2 * n, f"g{self.grown}-"))
        self.snapshot = copy.deepcopy(self.live)
        self.fired.add("grow")

    @precondition(lambda self: self.held is not None)
    @rule(where=st.floats(0.0, 1.0))
    def edit_inside_window(self, where: float) -> None:
        window = _held(self.state)
        assert window is not None
        idx = 1 + int(where * (window.compress_end - 2))  # any row the summary covers, past the system row
        self.live[idx] = {**self.live[idx], "content": f"edited {idx} " + "e" * _ROW}
        self.snapshot = copy.deepcopy(self.live)
        self.valid = False
        self.fired.add("edit")

    @rule()
    def compress(self) -> None:
        from agent.auxiliary_client import aux_progress_hook

        inline_before, pass_before = self.model.count("inline"), self.model.count("pass")
        splice = self.held is not None and self.valid and not self.stopped
        window = _held(self.state)
        with _released_once_waited(self.state._pending, self.model.gate), aux_progress_hook(lambda: None):
            compressed = self.cc.compress(copy.deepcopy(self.live), current_tokens=_THRESHOLD + 1)
        if self.model.gate is not None:
            self.model.gate.set()  # a cancelled pass closes its stream either way
        for thread in self.threads:
            thread.join(10)
        if splice:
            assert self.model.count("inline") == inline_before, "a matching held summary splices: no summary call"
            assert self.model.count("pass") == pass_before + (self.held == "running")
            assert "(pass)" in (self.cc._previous_summary or ""), "the pass's summary is the next iterative base"
            kept = self.live[window.compress_end:]
            for original, row in zip(kept, compressed[len(compressed) - len(kept):], strict=True):
                assert original["content"] in str(row.get("content")), "rows after the window stay verbatim"
            self.fired.add(f"splice-{self.held}")
            assert self.state._entry is not None, "until the transcript commits, a stopped or refused compaction can retry"
        else:
            assert self.model.count("inline") == inline_before + 1, "nothing usable held: summarised inline"
            assert self.state._entry is None, "a refused summary is dropped at once"
            self.fired.add("inline" if self.held is None else f"stale-{self.held}")
        # What the commit paths tell the engine once the compacted transcript is saved.
        self.cc.on_session_start(self.cc._session_id, boundary_reason="compression", old_session_id=self.cc._session_id)
        assert self.state._entry is None and self.state._pending is None, "a committed compaction consumes what was held"
        self.held, self.valid = None, True
        self.live = compressed
        self.snapshot = copy.deepcopy(self.live)
        self.live.extend(_rows(30, f"after{len(self.model.calls)}-"))
        self.snapshot = copy.deepcopy(self.live)

    @rule(kind=st.sampled_from(["focus", "here", "overflow", "memory"]))
    def compress_fresh(self, kind: str) -> None:
        kwargs = {"focus": {"focus_topic": "the auth bug"}, "here": {"fresh_summary": True},
                  "overflow": {"bypass_cooldown": True}, "memory": {"memory_context": "provider note"}}[kind]
        from agent.auxiliary_client import aux_progress_hook

        inline_before = self.model.count("inline")
        with _released_once_waited(self.state._pending, self.model.gate), aux_progress_hook(lambda: None):
            compressed = self.cc.compress(copy.deepcopy(self.live), current_tokens=_THRESHOLD + 1, **kwargs)
        if self.model.gate is not None:
            self.model.gate.set()
        for thread in self.threads:
            thread.join(10)
        assert self.model.count("inline") == inline_before + 1, f"{kind} asks for a summary of its own"
        assert self.state._entry is None and self.state._pending is None
        self.stopped = self.stopped or kind == "memory"
        self.held, self.valid = None, True
        self.live = [*compressed, *_rows(30, f"fresh{len(self.model.calls)}-")]
        self.snapshot = copy.deepcopy(self.live)
        self.fired.add(f"fresh-{kind}")

    @rule(kind=st.sampled_from(["reset", "end", "rebind-other", "release", "rebind-same"]))
    def boundary(self, kind: str) -> None:
        if kind == "rebind-same":
            before = _held(self.state)
            self.cc.bind_session_state(None, self.cc._session_id)
            assert _held(self.state) is before, "a same-session rebind keeps what is held"
            self.fired.add("rebind-same")
            return
        crossings = {
            "reset": self.cc.on_session_reset,
            "end": lambda: self.cc.on_session_end(self.cc._session_id, self.live),
            "rebind-other": lambda: self.cc.bind_session_state(None, self.cc._session_id + "-other"),
            "release": lambda: pc.release_for_agent(self.agent),
        }
        crossings[kind]()
        if self.model.gate is not None:
            self.model.gate.set()
        for thread in self.threads:
            thread.join(10)
        assert self.state._entry is None and self.state._pending is None, f"{kind} drops what was held"
        self.held, self.valid = None, True
        self.fired.add(f"boundary-{kind}")

    # -- invariants

    @invariant()
    def never_a_summary_and_a_pass_at_once(self) -> None:
        with self.state._lock:
            assert self.state._entry is None or self.state._pending is None

    @invariant()
    def at_most_one_pass_runs(self) -> None:
        assert sum(t.is_alive() for t in self.threads) <= 1

    @invariant()
    def a_pass_never_touches_the_live_transcript(self) -> None:
        assert self.live == self.snapshot


_COVERAGE: set[str] = set()


def _run_schedule(machine_cls: Any, steps: list[tuple[str, dict[str, Any]]]) -> set[str]:
    """Play a fixed schedule through *machine_cls* (its ``INVARIANTS`` checked after each step)."""
    machine = machine_cls()
    methods = vars(machine_cls)
    try:
        for name, kwargs in steps:
            methods[name](machine, **kwargs)
            for check in machine_cls.INVARIANTS:
                methods[check](machine)
        return set(machine.fired)
    finally:
        machine.teardown()


def test_prepared_lifecycle_state_machine() -> None:
    _COVERAGE.clear()
    run_state_machine_as_test(PreparedLifecycle, settings=MACHINE_SETTINGS)
    # Generated runs reach both sides of every decision; the fixed schedules below pin the rare orderings.
    assert {"prepare-started", "prepare-refused", "inline", "grow", "boundary-reset"} <= _COVERAGE, _COVERAGE


_RUNNING = ("prepare", {"gated": True, "origin": "tool-batch"})
_DONE = ("prepare", {"gated": False, "origin": "turn-end"})
_COMPRESS = ("compress", {})
_SCHEDULES = {
    "completed summary splices after growth": ([_DONE, ("grow", {"n": 4}), _COMPRESS], "splice-done"),
    "running pass is waited for and spliced": ([_RUNNING, ("grow", {"n": 2}), _COMPRESS], "splice-running"),
    "finished pass splices": ([_RUNNING, ("finish_pass", {}), _COMPRESS], "splice-done"),
    "held summary starts no second pass": ([_DONE, ("grow", {"n": 6}), _RUNNING, _COMPRESS], "splice-done"),
    "edited summary is refused": ([_DONE, ("edit_inside_window", {"where": 0.5}), _COMPRESS], "stale-done"),
    "edited running pass is refused": ([_RUNNING, ("edit_inside_window", {"where": 0.0}), _COMPRESS],
                                       "stale-running"),
    "edited first row is refused": ([_DONE, ("edit_inside_window", {"where": 0.0}), _COMPRESS], "stale-done"),
    "edited last row is refused": ([_DONE, ("edit_inside_window", {"where": 1.0}), _COMPRESS], "stale-done"),
    "memory context stops passes": ([_DONE, ("compress_fresh", {"kind": "memory"}), _DONE], "prepare-refused"),
    "memory context stops passes for the agent, not the chat": (
        [("compress_fresh", {"kind": "memory"}), ("boundary", {"kind": "reset"}), _DONE], "prepare-refused"),
    "focus never splices": ([_DONE, ("compress_fresh", {"kind": "focus"}), _DONE, _COMPRESS], "splice-done"),
    "here never splices": ([_RUNNING, ("compress_fresh", {"kind": "here"})], "fresh-here"),
    "overflow recovery never splices": ([_DONE, ("compress_fresh", {"kind": "overflow"})], "fresh-overflow"),
    "reset drops a running pass": ([_RUNNING, ("boundary", {"kind": "reset"}), _COMPRESS], "inline"),
    "session end drops a summary": ([_DONE, ("boundary", {"kind": "end"}), _COMPRESS], "inline"),
    "rebind to another chat drops it": ([_RUNNING, ("boundary", {"kind": "rebind-other"}), _COMPRESS], "inline"),
    "agent release drops it": ([_DONE, ("boundary", {"kind": "release"}), _COMPRESS], "inline"),
    "same-session rebind keeps it": ([_DONE, ("boundary", {"kind": "rebind-same"}), _COMPRESS], "splice-done"),
    "same-session rebind keeps a running pass": ([_RUNNING, ("boundary", {"kind": "rebind-same"}), _COMPRESS],
                                                 "splice-running"),
}


@pytest.mark.parametrize("name", list(_SCHEDULES))
def test_prepared_lifecycle_schedule(name: str) -> None:
    steps, expected = _SCHEDULES[name]
    assert expected in _run_schedule(PreparedLifecycle, steps)


# --- Deferral ----------------------------------------------------------------------------------------------------


_DEFER_SETTINGS = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@pytest.fixture(scope="module")
def running_pass_agent(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """One real agent whose real ``PreparedCompaction`` holds a running pass for the whole module."""
    agent = _real_agent(_home())
    model = _wire(agent)
    model.gate = threading.Event()
    rows = [{"role": "system", "content": "sys"}, *[{**row, "message_uid": f"uid-{i}"} for i, row in
                                                     enumerate(_rows(30, "d"))]]
    _usage(agent.context_compressor, _BAND_TOKENS)
    thread = pc.maybe_prepare(agent, rows, origin="tool-batch")
    assert thread is not None
    yield agent, model, rows, thread
    model.gate.set()
    thread.join(10)
    agent.close()


@_DEFER_SETTINGS
@example(reserve=1024, overflow=False, shape="same", tokens=_THRESHOLD + 200, switched=False)
@example(reserve=1024, overflow=False, shape="appended", tokens=_THRESHOLD + 200, switched=False)
@example(reserve=None, overflow=False, shape="same", tokens=_THRESHOLD + 200, switched=False)
@example(reserve=60_000, overflow=False, shape="same", tokens=_THRESHOLD + 200, switched=False)
@example(reserve=1024, overflow=True, shape="same", tokens=_THRESHOLD + 200, switched=False)
@example(reserve=1024, overflow=False, shape="head_moved", tokens=_THRESHOLD + 200, switched=False)
@example(reserve=1024, overflow=False, shape="edited", tokens=_THRESHOLD + 200, switched=False)
@example(reserve=1024, overflow=False, shape="other_session", tokens=_THRESHOLD + 200, switched=False)
@example(reserve=1024, overflow=False, shape="same", tokens=-1, switched=False)
@example(reserve=1024, overflow=False, shape="same", tokens=True, switched=False)
@example(reserve=1024, overflow=False, shape="same", tokens=_THRESHOLD + 200, switched=True)
@given(
    reserve=st.sampled_from([None, 1_024, 60_000]), overflow=st.booleans(),
    shape=st.sampled_from(["same", "appended", "head_moved", "edited", "other_session"]),
    tokens=st.sampled_from([_THRESHOLD + 200, -1, True]), switched=st.booleans(),
)
def test_deferral_joins_only_a_running_matching_pass_that_fits(
    running_pass_agent, reserve, overflow, shape, tokens, switched,
):
    agent, _model, rows, _thread = running_pass_agent
    cc = agent.context_compressor
    sid = cc._session_id
    messages = copy.deepcopy(rows)
    if shape == "appended":
        messages += _rows(4, "late")
    elif shape == "head_moved":
        messages.insert(1, {"role": "user", "content": "new head " + "h" * _ROW, "message_uid": "uid-head"})
    elif shape == "edited":
        messages[4] = {**messages[4], "content": "rewritten " + "w" * _ROW}
    agent._deferred_prepared_pass = None
    agent._noted_output_reserve = None
    if reserve is not None:
        pc.note_output_reserve(agent, reserve)
    model_name = agent.model
    if switched:  # the cap noted for one model says nothing about the next request on another
        agent.model = "another/model"
    if shape == "other_session":
        cc._session_id = agent.session_id = sid + "-rotated"
    try:
        deferred = pc.defer_for_running_prepared(agent, messages, tokens, provider_overflow=overflow)
        expected = (reserve == 1_024 and not overflow and not switched and shape in ("same", "appended")
                    and tokens == _THRESHOLD + 200)
        assert deferred is expected
        assert pc.is_deferred_prepared_active(agent) is expected
        assert pc.has_deferred_prepared_guard(agent) is expected
    finally:
        cc._session_id = agent.session_id = sid
        agent.model = model_name


def test_deferral_guard_outlives_the_pass_for_the_retry_cycle_only() -> None:
    agent = _real_agent(_home())
    try:
        model = _wire(agent)
        model.gate = threading.Event()
        rows = [{"role": "system", "content": "sys"}, *_rows(30, "g")]
        _usage(agent.context_compressor, _BAND_TOKENS)
        thread = pc.maybe_prepare(agent, rows, origin="turn-end")
        assert thread is not None
        pc.note_output_reserve(agent, 1_024)
        assert pc.defer_for_running_prepared(agent, rows, _THRESHOLD + 200)
        thread_pending = agent._deferred_prepared_pass[1]
        assert pc.maybe_prepare(agent, rows, origin="turn-end") is None, "deferral never starts a second pass"
        model.gate.set()
        thread.join(10)
        assert pc.has_deferred_prepared_guard(agent), "the retry cycle still owes its full-wire fit check"
        assert pc.has_deferred_prepared_guard(agent)
        assert not pc.is_deferred_prepared_active(agent), "the pass finished: nothing to wait for"
        assert agent._deferred_prepared_pass is None
        assert not pc.defer_for_running_prepared(agent, rows, _THRESHOLD + 200), "a finished pass is never joined"
        assert model.count("pass") == 1
        agent._deferred_prepared_pass = (agent.session_id, thread_pending)
        agent.session_id = agent.session_id + "-rotated"
        assert not pc.has_deferred_prepared_guard(agent), "another session's guard is not this retry cycle's"
        assert agent._deferred_prepared_pass is None
    finally:
        agent.close()


@pytest.mark.parametrize("ending", ["cancelled", "replaced_state", "unknown_window"])
def test_a_cancelled_replaced_or_unsized_pass_is_never_joined(ending: str) -> None:
    agent = _real_agent(_home())
    try:
        model = _wire(agent)
        model.gate = threading.Event()
        cc = agent.context_compressor
        rows = [{"role": "system", "content": "sys"}, *_rows(30, "c")]
        _usage(cc, _BAND_TOKENS)
        thread = pc.maybe_prepare(agent, rows, origin="tool-batch")
        assert thread is not None
        pc.note_output_reserve(agent, 1_024)
        assert pc.defer_for_running_prepared(agent, rows, _THRESHOLD + 200), "control: a fitting turn joins it"
        agent._deferred_prepared_pass = None
        if ending == "cancelled":
            cc.prepared_compaction._pending.cancel("host_cancelled")
        elif ending == "replaced_state":
            cc.prepared_compaction = pc.PreparedCompaction()
        else:
            cc.context_length = None
        try:
            assert not pc.defer_for_running_prepared(agent, rows, _THRESHOLD + 200)
            assert not pc.is_deferred_prepared_active(agent)
        finally:
            cc.context_length = 40_960
            model.gate.set()
            thread.join(10)
    finally:
        agent.close()


# --- CommitFence -------------------------------------------------------------------------------------------------


class CommitFence(RuleBasedStateMachine):
    """A real fence, a worker thread that holds an admitted commit, and a host that cancels or revokes."""

    INVARIANTS = ("cancelled_view_matches", "commit_in_flight_matches", "release_runs_once_requested")

    def __init__(self) -> None:
        super().__init__()
        from agent.compaction.persistence.locks import CompressionCommitFence

        self.now = 1_000.0
        self.fence = CompressionCommitFence(total_ceiling_seconds=60, monotonic=lambda: self.now)
        self.committing: threading.Thread | None = None
        self.release_commit = threading.Event()
        self.cancelled = False  # cancellation won before a commit
        self.revoked = False
        self.started_ever = False
        self.expired = False
        self.registered = False
        self.requested = False
        self.retained = False  # a timed-out worker is still alive: its lock must outlive the cancellation
        self.release_calls = 0
        self.fired: set[str] = set()

    def teardown(self) -> None:
        self.release_commit.set()
        if self.committing is not None:
            self.committing.join(10)
        _FENCE_COVERAGE.update(self.fired)

    def _request(self) -> None:
        if not self.retained:  # a retained lock ignores the request; a later one releases it
            self.requested = True

    def _refused(self) -> bool:
        return self.cancelled or self.revoked or self.expired

    @precondition(lambda self: self.committing is None)
    @rule()
    def begin_commit(self) -> None:
        admitted: list[bool] = []
        entered = threading.Event()
        self.release_commit = threading.Event()
        release = self.release_commit

        def worker() -> None:
            ok = self.fence.begin_commit()
            admitted.append(ok)
            entered.set()
            if ok:
                release.wait(10)
                self.fence.finish_commit()

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        assert entered.wait(10)
        expected = not self._refused()
        assert admitted == [expected]
        if expected:
            self.committing, self.started_ever = thread, True
            self.fired.add("commit-admitted")
        else:
            thread.join(10)
            self.cancelled = True  # a refused begin_commit records the cancellation
            if self.revoked:
                self._request()
            self.fired.add("commit-refused")

    @precondition(lambda self: self.committing is not None)
    @rule()
    def finish_commit(self) -> None:
        assert self.committing is not None
        self.release_commit.set()
        self.committing.join(10)
        assert not self.committing.is_alive()
        self.committing = None
        if self.revoked:
            self._request()
        self.fired.add("commit-finished")

    @rule()
    def cancel(self) -> None:
        if self.committing is not None:
            out: list[bool] = []
            host = threading.Thread(target=lambda: out.append(self.fence.cancel_before_commit()), daemon=True)
            host.start()
            host.join(0.3)
            assert host.is_alive(), "cancel must wait for an admitted commit to finish"
            assert self.fence.try_cancel_before_commit() is None, "a non-blocking cancel never waits"
            self.finish_commit()
            host.join(10)
            assert out == [False], "the commit won: cancellation reports it lost"
            self.fired.add("cancel-waited")
            return
        won = self.fence.cancel_before_commit()
        assert won is (not self.started_ever)
        if won:
            self.cancelled = True
            self.fired.add("cancel-won")
        else:
            self.fired.add("cancel-lost")

    @rule()
    def revoke(self) -> None:
        self.fence.revoke_commit_admission()
        self.revoked = True
        if self.committing is None:
            self._request()
        self.fired.add("revoke")

    @rule()
    def expire(self) -> None:
        self.now += 61
        self.expired = True
        self.fired.add("expire")

    @precondition(lambda self: not self.registered)
    @rule()
    def register_release(self) -> None:
        def release() -> None:
            self.release_calls += 1

        ran = self.fence.register_cancelled_lock_release(release)
        assert ran is self.requested, "a release requested before publication runs at publication"
        self.registered = True
        self.fired.add("register")

    @rule()
    def host_releases_after_cancel(self) -> None:
        if self.committing is not None:
            return
        self.fence.release_cancelled_compression_lock()
        self._request()
        self.fired.add("host-release")

    @rule()
    def retain(self) -> None:
        self.fence.retain_compression_lock_until_worker_done()
        self.retained = True
        self.fired.add("retain")

    @rule()
    def worker_exited(self) -> None:
        self.fence.allow_cancelled_lock_release()
        self.retained = False
        self.fired.add("allow")

    @invariant()
    def cancelled_view_matches(self) -> None:
        assert self.fence.is_cancelled is self._refused()

    @invariant()
    def commit_in_flight_matches(self) -> None:
        assert self.fence.commit_in_flight is (self.committing is not None)

    @invariant()
    def release_runs_once_requested(self) -> None:
        assert (self.release_calls > 0) is (self.registered and self.requested)


_FENCE_COVERAGE: set[str] = set()
_FENCE_SETTINGS = settings(max_examples=60, stateful_step_count=12, deadline=None,
                           suppress_health_check=[HealthCheck.too_slow])


def test_commit_fence_state_machine() -> None:
    _FENCE_COVERAGE.clear()
    run_state_machine_as_test(CommitFence, settings=_FENCE_SETTINGS)
    assert {"commit-admitted", "commit-refused", "cancel-won", "revoke", "register"} <= _FENCE_COVERAGE, _FENCE_COVERAGE


_FENCE_SCHEDULES = {
    "cancel waits for an admitted commit": ([("begin_commit", {}), ("cancel", {})], "cancel-waited"),
    "a finished commit beats a later cancel": ([("begin_commit", {}), ("finish_commit", {}), ("cancel", {})],
                                               "cancel-lost"),
    "cancel first refuses the commit": ([("cancel", {}), ("begin_commit", {})], "commit-refused"),
    "an expired deadline refuses the commit": ([("expire", {}), ("begin_commit", {})], "commit-refused"),
    "revocation refuses and releases": ([("register_release", {}), ("revoke", {}), ("begin_commit", {})],
                                        "commit-refused"),
    "revocation mid-commit releases at its end": ([("register_release", {}), ("begin_commit", {}), ("revoke", {}),
                                                   ("finish_commit", {})], "commit-finished"),
    "a request before publication runs at publication": ([("cancel", {}), ("host_releases_after_cancel", {}),
                                                          ("register_release", {})], "register"),
    "a retained lock outlives the cancellation": ([("register_release", {}), ("retain", {}), ("expire", {}),
                                                   ("host_releases_after_cancel", {})], "host-release"),
    "the worker's exit lets the release through": ([("register_release", {}), ("retain", {}),
                                                    ("host_releases_after_cancel", {}), ("worker_exited", {}),
                                                    ("host_releases_after_cancel", {})], "allow"),
}


@pytest.mark.parametrize("name", list(_FENCE_SCHEDULES))
def test_commit_fence_schedule(name: str) -> None:
    steps, expected = _FENCE_SCHEDULES[name]
    assert expected in _run_schedule(CommitFence, steps)


# --- FenceRegistration ---------------------------------------------------------------------------------------


class FenceRegistration(RuleBasedStateMachine):
    """Overlapping ``AIAgent._compress_context`` attempts, each with its own fence, finishing in any order."""

    def __init__(self) -> None:
        super().__init__()
        self.agent = _real_agent(_home())
        cc = self.agent.context_compressor
        cc.context_length, cc.threshold_tokens, cc.tail_token_budget = 40_960, _THRESHOLD, 2_500
        cc.protect_first_n, cc.protect_last_n = 3, 5
        self.gates: dict[str, threading.Event] = {}
        self.entered: dict[str, threading.Event] = {}

        def summary(messages: Any, prompt_started_at: float, data_use: Any = frozenset()) -> str:
            name = threading.current_thread().name
            self.entered[name].set()
            assert self.gates[name].wait(20), f"attempt {name} never released"
            return f"## Goal\nContinue.\n## Progress\nSummary by {name}."

        cc._call_summary_llm = summary
        self.rows = [{"role": "system", "content": "sys"}, *_rows(30, "f")]
        self.live: list[tuple[str, Any, threading.Thread]] = []  # in start order
        self.errors: list[BaseException] = []
        self.started = 0
        self.fired: set[str] = set()

    def teardown(self) -> None:
        for gate in self.gates.values():
            gate.set()
        for _name, _fence, thread in self.live:
            thread.join(20)
        self.agent.close()
        _REGISTRATION_COVERAGE.update(self.fired)

    def _slot(self) -> Any:
        return vars(self.agent).get("_active_compression_commit_fence")

    @precondition(lambda self: len(self.live) < 3)
    @rule()
    def start_attempt(self) -> None:
        from agent.compaction.conversation_compression import CompressionCommitFence

        self.started += 1
        name = f"attempt-{self.started}"
        fence = CompressionCommitFence()
        self.gates[name], self.entered[name] = threading.Event(), threading.Event()

        def run() -> None:
            try:
                self.agent._compress_context(copy.deepcopy(self.rows), "sys", commit_fence=fence, force=True)
            except BaseException as exc:  # recorded and asserted on the test thread
                self.errors.append(exc)

        thread = threading.Thread(target=run, name=name, daemon=True)
        thread.start()
        assert self.entered[name].wait(20), "the attempt reached its summary call"
        self.live.append((name, fence, thread))
        self.fired.add(f"start-{len(self.live)}")

    @precondition(lambda self: bool(self.live))
    @rule(which=st.floats(0.0, 1.0))
    def finish_attempt(self, which: float) -> None:
        idx = min(int(which * len(self.live)), len(self.live) - 1)
        name, _fence, thread = self.live.pop(idx)
        self.gates[name].set()
        thread.join(20)
        assert not thread.is_alive()
        self.fired.add("finish-newest" if idx == len(self.live) else "finish-older")

    @invariant()
    def slot_tracks_the_newest_live_attempt(self) -> None:
        assert not self.errors, self.errors
        if self.live:
            assert self._slot() is self.live[-1][1], "hard_interrupt() must see the newest live attempt's fence"
        else:
            assert "_active_compression_commit_fence" not in vars(self.agent), "no live attempt: no fence"


_REGISTRATION_COVERAGE: set[str] = set()
_REGISTRATION_SETTINGS = settings(max_examples=10, stateful_step_count=8, deadline=None,
                                  suppress_health_check=[HealthCheck.too_slow])


def test_fence_registration_state_machine() -> None:
    _REGISTRATION_COVERAGE.clear()
    run_state_machine_as_test(FenceRegistration, settings=_REGISTRATION_SETTINGS)
    assert {"start-2", "finish-newest", "finish-older"} <= _REGISTRATION_COVERAGE, _REGISTRATION_COVERAGE


# --- owner identity of a resumed child's effect fence --------------------------------------------------------


_OWNER_SETTINGS = settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow],
                           phases=(Phase.explicit, Phase.reuse, Phase.generate))


@_OWNER_SETTINGS
@given(segments=st.integers(1, 4), resume_from=st.integers(0, 3), strangers=st.sets(
    st.sampled_from(["branch", "other", "delegate"]), min_size=1))
def test_resumed_child_fence_belongs_to_the_conversation_root(segments, resume_from, strangers):
    import json

    from agent.subagents import effect_fence
    from agent.subagents.owner_identity import durable_owner_id
    from persistence.conversation.messages import NewMessage
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    with tempfile.TemporaryDirectory(prefix="owner-") as tmp:
        home = Path(tmp)
        with open_persistence(profile_scope(home=home)) as db:
            chain = [f"seg-{i}" for i in range(segments)]
            seed_session(db, chain[0], "cli")
            for prev, nxt in itertools.pairwise(chain):
                db.sessions.end(prev, "compression")
                seed_session(db, nxt, "cli", parent_session_id=prev)
            others = {
                "branch": ("cli", {"parent_session_id": chain[0], "model_config": {"_branched_from": chain[0]}}),
                "other": ("cli", {}),
                "delegate": ("subagent", {"parent_session_id": chain[0], "model_config": {"_delegate_from": chain[0]}}),
            }
            for name in strangers:
                source, kwargs = others[name]
                seed_session(db, f"x-{name}", source, **kwargs)
            seed_session(db, "child", "subagent", parent_session_id=chain[0],
                         model_config={"_delegate_from": chain[0]})
            call = {"id": "c1", "type": "function",
                    "function": {"name": "remote_submit", "arguments": json.dumps({"ticket": "T-1"})}}
            db.messages.append("child", NewMessage(role="user", content="file the ticket"))
            db.messages.append("child", NewMessage(role="assistant", content="", tool_calls=(call,)))
            history = effect_fence.saved_transcript(db, "sa-1", "child")

            owners = {seg: durable_owner_id(seg, None, store=db, strict=True) for seg in chain}
            assert set(owners.values()) == {chain[0]}, "every segment of the conversation is one owner"
            first = chain[min(resume_from, segments - 1)]
            effect_fence.reconcile("sa-1", owners[first], "child", history, home=home)
            for seg in chain:  # a continue after any compaction is the same owner
                effect_fence.reconcile("sa-1", owners[seg], "child", history, home=home)
            for name in strangers:
                stranger = durable_owner_id(f"x-{name}", None, store=db, strict=True)
                assert stranger != chain[0], f"a {name} is its own conversation"
                with pytest.raises(ValueError, match="different parent"):
                    effect_fence.reconcile("sa-1", stranger, "child", history, home=home)
            assert effect_fence._load("sa-1", home=home)["owner"] == chain[0]


# --- lock-contended overflow defers, never exhausts -----------------------------------------------------------


class _ChatServer:
    """A loopback OpenAI-compatible endpoint answering each request with the next scripted status."""

    def __init__(self) -> None:
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.script: list[int] = []
        self.requests = 0
        self.on_request: Any = None  # called before each reply (e.g. a lock holder lets go)
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])) or b"{}")
                server.requests += 1
                if server.on_request is not None:
                    server.on_request()
                status = server.script.pop(0) if server.script else 200
                if status != 200:
                    payload = json.dumps({"error": {"message": "Request entity too large", "code": status}}).encode()
                    self.send_response(status)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                message = {"role": "assistant", "content": "Recovered after the lock was released"}
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("content-type", "text/event-stream")
                    self.end_headers()
                    for chunk in (
                        {"choices": [{"index": 0, "delta": message, "finish_reason": None}]},
                        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 900, "completion_tokens": 9, "total_tokens": 909}},
                    ):
                        frame = {"id": "c1", "object": "chat.completion.chunk", "created": 1,
                                 "model": body.get("model", "test-model"), **chunk}
                        self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                payload = json.dumps({
                    "id": "c1", "object": "chat.completion", "created": 1, "model": body.get("model", "test-model"),
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 900, "completion_tokens": 9, "total_tokens": 909},
                }).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}/v1"
        self._thread = threading.Thread(target=lambda: self._httpd.serve_forever(poll_interval=0.05), daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture(scope="module")
def chat_server() -> Any:
    server = _ChatServer()
    yield server
    server.close()


_LOCK_SETTINGS = settings(max_examples=6, deadline=None, suppress_health_check=[HealthCheck.too_slow],
                          phases=(Phase.explicit, Phase.reuse, Phase.generate))

# The competing holders below hold a real lock row the turn must lose: this process' pid keeps them live for the
# dead-owner probe even where a bare pid is trusted (no PID namespaces, so no pidns= stamp), with the tid/agent/
# nonce still telling them apart from this process' own holder.
_RIVAL_HOLDERS = (
    f"pid={os.getpid()}:tid=1:agent=deadbeef:nonce=abcd1234",
    f"pid={os.getpid()}:tid=9:agent=0:nonce=0",
)


@pytest.mark.parametrize("holder", _RIVAL_HOLDERS)
def test_every_rival_holder_is_never_reclaimed_as_a_dead_owner(holder, monkeypatch):
    """A platform without PID namespaces (macOS, Windows) trusts an unstamped ``pid=``, so the probe really runs
    there: a fixed foreign pid frees the row and the lock-defer turns below never wait on a live holder."""
    import process_identity

    monkeypatch.setattr(process_identity, "_local_pid_namespace", lambda: process_identity._UNSUPPORTED)
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    assert process_identity.holder_process_is_dead(f"pid={gone.pid}:tid=2:agent=0:nonce=0")  # the probe does run
    assert not process_identity.holder_process_is_dead(holder)


@_LOCK_SETTINGS
@given(holder=st.sampled_from(_RIVAL_HOLDERS), holder_finishes_during_wait=st.booleans())
def test_overflow_while_another_path_holds_the_lock_waits_and_recovers(chat_server, holder, holder_finishes_during_wait):
    """A provider 413 whose compaction loses the real per-session lock waits for the holder, never summarising
    meanwhile. A holder that lets go while the turn waits has the same turn compact for real before its next send
    and answer; one that
    outlasts the wait ends the turn as a soft deferral (the user turn kept, no session wipe) that spends no
    attempt: once the holder lets go, the next 413 compacts and the retried request is answered."""
    from agent.compaction import conversation_compression
    from agent.title_generator import wait_for_title_upgrades
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from tests.fixtures.storage_seed import seed_messages, seed_session

    idle_seconds = conversation_compression.resolve_context_compression_timeouts()[0]
    with tempfile.TemporaryDirectory(prefix="lock-defer-") as tmp:
        home = Path(tmp)
        db = open_persistence(profile_scope(home=home), eager=True)
        try:
            sid = "lock-defer"
            seed_session(db, sid, "cli", model="test-model")
            history = _rows(30, "h")
            seed_messages(db, sid, *history)
            agent = AIAgent(
                api_key="test-key-1234567890", base_url=chat_server.url, model="test-model", quiet_mode=True,
                skip_context_files=True, skip_memory=True, enabled_toolsets=[], persistence=db, session_db=db,
                session_id=sid,
            )
            agent.save_trajectories = False
            agent._compression_feasibility_checked = True
            model = _wire(agent)
            waited: list[tuple[Any, int]] = []

            def turn_waits(_kind: str, message: str) -> None:
                """The turn that lost the lock shows it waits (each compaction attempt also announces this status,
                before it tries the lock): record who holds the lock and whether anything summarised."""
                if message != conversation_compression.COMPACTION_STATUS or waited:
                    return
                if not agent._compression_skipped_due_to_lock:
                    return
                waited.append((db.coordination.get_compression_lock_holder(session_id=sid), len(model.calls)))
                if holder_finishes_during_wait:
                    db.coordination.release_compression_lock(session_id=sid, holder=holder)

            agent.status_callback = turn_waits
            try:
                assert db.coordination.try_acquire_compression_lock(session_id=sid, holder=holder, ttl_seconds=300)
                sent_before = chat_server.requests
                if holder_finishes_during_wait:
                    # The holder saved nothing: the turn's own pass compacts after the wait, before the next send.
                    chat_server.script = [413]
                    first = agent.run_conversation("next question", conversation_history=copy.deepcopy(history))
                else:
                    # The holder outlasts a short wait budget instead of the production ceiling.
                    chat_server.script = [413]
                    with mock.patch.object(conversation_compression, "resolve_context_compression_timeouts",
                                           lambda *_args, **_kwargs: (idle_seconds, 0.2)):
                        first = agent.run_conversation("next question", conversation_history=copy.deepcopy(history))
                assert waited == [(holder, 0)], "the turn waited while the holder had the lock, never summarising"
                if holder_finishes_during_wait:
                    assert first.get("completed") is True, first
                    assert first["final_response"] == "Recovered after the lock was released"
                    assert not first.get("compression_exhausted") and not first.get("compression_deferred")
                    assert chat_server.requests - sent_before == 2, "the rejected request was re-sent uncompacted"
                    assert model.count("inline") == 1
                    assert db.coordination.get_compression_lock_holder(session_id=sid) is None, "lock leaked"
                    return
                assert first.get("compression_deferred") is True, first
                assert not first.get("compression_exhausted")
                assert first.get("failed") is False and first.get("completed") is False
                assert model.calls == [], "the lock loser never summarised"
                assert db.coordination.get_compression_lock_holder(session_id=sid) == holder

                db.coordination.release_compression_lock(session_id=sid, holder=holder)
                chat_server.script = [413]
                retried = agent.run_conversation("next question", conversation_history=copy.deepcopy(history))
                assert retried.get("completed") is True, retried
                assert retried["final_response"] == "Recovered after the lock was released"
                assert not retried.get("compression_exhausted") and not retried.get("compression_deferred")
                assert model.count("inline") == 1
                assert db.coordination.get_compression_lock_holder(session_id=sid) is None, "lock leaked"
            finally:
                agent.close()
        finally:
            wait_for_title_upgrades()  # that thread holds the store open past our close and would write in ``tmp``
            db.close()


def test_lock_lost_passes_before_the_overflow_spend_no_attempt(chat_server) -> None:
    """Turn-start and pre-send compactions lose the lock to another holder and leave the request unchanged; the
    holder lets go while the provider answers 413. With a budget of ONE attempt the 413 recovery still compacts
    and the retry is answered: the lock-lost passes were refunded, not counted as attempts."""
    from agent.title_generator import wait_for_title_upgrades
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from tests.fixtures.storage_seed import seed_messages, seed_session

    holder = _RIVAL_HOLDERS[0]
    with tempfile.TemporaryDirectory(prefix="lock-refund-") as tmp:
        home = Path(tmp)
        db = open_persistence(profile_scope(home=home), eager=True)
        try:
            sid = "lock-refund"
            seed_session(db, sid, "cli", model="test-model")
            history = _rows(30, "r")
            seed_messages(db, sid, *history)
            agent = AIAgent(
                api_key="test-key-1234567890", base_url=chat_server.url, model="test-model", quiet_mode=True,
                skip_context_files=True, skip_memory=True, enabled_toolsets=[], persistence=db, session_db=db,
                session_id=sid,
            )
            agent.save_trajectories = False
            agent._compression_feasibility_checked = True
            agent.max_compression_attempts = 1
            model = _wire(agent)
            agent.context_compressor.threshold_tokens = 4_000  # every request of this turn is over the trigger
            released: list[int] = []

            def holder_lets_go() -> None:
                if not released:
                    released.append(1)
                    db.coordination.release_compression_lock(session_id=sid, holder=holder)

            try:
                assert db.coordination.try_acquire_compression_lock(session_id=sid, holder=holder, ttl_seconds=300)
                chat_server.script, chat_server.on_request = [413], holder_lets_go
                result = agent.run_conversation("next question", conversation_history=copy.deepcopy(history))
            finally:
                chat_server.on_request = None
                agent.close()
            assert released, "the oversized request reached the provider while the lock was held"
            assert result.get("completed") is True, result
            assert not result.get("compression_exhausted") and not result.get("compression_deferred")
            assert model.count("inline") >= 1
            assert db.coordination.get_compression_lock_holder(session_id=sid) is None, "lock leaked"
        finally:
            wait_for_title_upgrades()  # that thread holds the store open past our close and would write in ``tmp``
            db.close()
