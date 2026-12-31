"""Zero-mock Hypothesis properties: the stalled-summary fallback and compression worker isolation."""

# == Group E: compression stall fallback and compression worker isolation ==
#
# Replaces tests/agent/test_compression_stall_fallback.py and tests/agent/test_compression_worker_isolation.py
# with zero-mock properties. Every example builds a real ``AIAgent`` (or a real ``ContextCompressor``) against
# loopback ``FakeLLMServer`` instances and, where rows matter, a private real SQLite store opened with
# ``open_persistence`` inside its own ``TemporaryDirectory``. Configuration reaches production through the
# isolated ``$HERMES_HOME/config.yaml`` (``hermes_home.point_to_llm``) or ``session_auxiliary_scope`` (the real
# per-session auxiliary config overlay), never through a patched loader.
#
# Stand-ins, each at a boundary:
#   * the summariser behind each loopback server (network boundary): the primary route answers a summary request
#     with ``Hang`` (connection open, zero tokens: a real stall) or blocks on a test-owned gate; the fallback
#     server answers with a summary ``Text``, an ``Error`` or its own ``Hang``;
#   * ``_e_MutatingEngine``, a real ``ContextEngine`` plugin that rewrites its input list in place and then blocks
#     on a gate (the legacy/plugin engine contract);
#   * ``_e_GatedCompressor``, a ``ContextCompressor`` whose ``compress`` waits on a gate before running the shipped
#     ``compress`` unchanged (a slow engine entry, released by the test after the host gave up);
#   * the host-side worker adapters: ``run_compress_context_with_progress_timeout`` is the host contract the gateway
#     hygiene path uses, so the tests pass it a worker that calls the real ``AIAgent._compress_context`` with the
#     host's fence. The adapter only records the fences it was handed; one cell moves the fence deadline the way
#     a prompt-reading summariser does (``fence.extend_deadline``), and the race cells arm the real compressor
#     cooldown with ``record_timeout_failure`` after the primary unwound (the #112387 ordering).
#
# Properties:
#   E1. Fallback-route resolution: ``auxiliary.compression.fallback_chain`` resolves to its first entry that is a
#       mapping with a provider and a model, carrying that entry's credentials, base URL and float timeout, labelled
#       by its index; no usable entry resolves to nothing.
#   E2. A pinned summary route reaches the wire verbatim (model, credential, endpoint, compression task config),
#       is honoured for its timeout, is single-use, and the compressor's own main-model retry after it fails goes to
#       the normal route instead of re-issuing the failed one.
#   E3. Stall fallback, end to end through the host: an aborted stall is retried exactly once on the configured
#       chain, on a freshly minted host fence that shares the original deadline, and only when a usable entry
#       exists, no explicit stop was requested and the shared budget (including a prompt-read extension) still
#       funds it. A recovered retry publishes its compaction with no degrade report; every other outcome returns
#       the caller's list unchanged with the degraded prompt and exactly one degrade report. A retry that runs
#       after the primary armed its cooldown completes only through the host's ``fallback_worker`` with the
#       cooldown bypassed.
#   E4. Worker isolation: when the host gives up on an engine that mutates its input in place, the caller's live
#       transcript is untouched while the worker is still blocked and after it finishes (the engine got a
#       snapshot), and a timed-out owner blocked in a protected provider call gives back its shared pool slot.
#   E5. Stale holder (#76354 F4): after a host timeout a new holder can take the durable compression lease while
#       the old summary is still blocked; once released, the old worker cannot release that lease, publish rows,
#       rotate the session, touch the cooldown or pay for a summary.
#
# Not covered (kept in the legacy file's place, see proof_e.md): the agent-owned wrap handing its stall retry to the
# ``same_turn_fallback_recovery`` worker. Reaching that retry needs an idle window under the 300 s compression floor,
# which configuration cannot express; E3 pins the host's ``fallback_worker`` hand-off and the bypass instead.


from __future__ import annotations

import contextlib
import copy
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, given, settings
from hypothesis import strategies as st

from agent.compaction.context_compressor import ContextCompressor
from agent.context_engine import ContextEngine
from persistence_assembly import open_persistence, profile_scope
from tests.fakes.fake_llm_provider import MODEL_ID, Error, FakeLLMServer, Hang, Text
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.waiting import wait_until

_e_SUMMARY = "## Goal\nKeep going.\n## Progress\nEarlier turns were summarised by the fallback route. " + "detail " * 20
_e_SID = "group-e-session"
_e_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
# Agent-level examples cost about a second each and any non-minimal draw makes Hypothesis parse every loaded repo
# module for constants (seconds, once per process), so each pinned cell runs its one derandomized example and the
# reachable cells (outcome, chain shape, budget, stop, race, fence minting) are spelled out as parameters.
_e_SLOW = settings(max_examples=1, deadline=None, phases=_e_PHASES,
                   suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
_e_IDLE = 0.6  # host idle window for the stall cells; the hung summary request never answers inside it


@pytest.fixture(scope="module")
def e_servers() -> Iterator[tuple[FakeLLMServer, FakeLLMServer]]:
    """The primary loopback provider and a second one that only the fallback route names."""
    with FakeLLMServer() as main, FakeLLMServer() as fallback:
        yield main, fallback


@pytest.fixture
def e_llm(e_servers: tuple[FakeLLMServer, FakeLLMServer], hermes_home: Any,
          tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[FakeLLMServer, FakeLLMServer, Any]]:
    """The isolated home routes the main model and the auto auxiliary route to the primary server."""
    from agent import auxiliary_client

    main, fallback = e_servers
    main.reset()
    fallback.reset()
    hermes_home.point_to_llm(main)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    auxiliary_client.shutdown_cached_clients()
    yield main, fallback, hermes_home
    auxiliary_client.shutdown_cached_clients()


@contextmanager
def _e_agent(main: FakeLLMServer, *, sid: str = _e_SID, seed: list[dict[str, Any]] | None = None,
             platform: str = "cli") -> Iterator[tuple[Any, Any]]:
    """A real ``AIAgent`` on the primary loopback with a private real store (seeded session)."""
    from run_agent import AIAgent

    with tempfile.TemporaryDirectory(prefix="group-e-store-") as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)))
        try:
            seed_session(store, sid, platform)
            for row in seed or []:
                seed_messages(store, sid, row)
            agent = AIAgent(
                base_url=main.base_url, api_key="sk-fake-test", provider="custom", model=MODEL_ID,
                quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                session_id=sid, persistence=store,
            )
            yield agent, store
        finally:
            store.close()


# A drawn phrase repeated to a realistic turn length. Built from small draws: a large free-text draw makes
# Hypothesis spend seconds per example on generation and trips its large-base-example health check.
_e_WORDS = st.tuples(
    st.sampled_from(["deploy", "schema", "billing", "router", "cache", "parser", "ledger", "queue"]),
    st.integers(min_value=0, max_value=9_999),
).map(lambda t: f"{t[0]} step {t[1]} " * 60)


@st.composite
def _e_transcripts(draw: st.DrawFn) -> list[dict[str, Any]]:
    """Completed exchanges long enough that the shipped compressor has a middle to summarise."""
    pairs = draw(st.lists(st.tuples(_e_WORDS, _e_WORDS), min_size=10, max_size=12))
    rows: list[dict[str, Any]] = []
    for i, (ask, answer) in enumerate(pairs):
        rows += [{"role": "user", "content": f"ask {i}: {ask}"}, {"role": "assistant", "content": f"answer {i}: {answer}"}]
    return rows


_e_NAMES = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-", min_size=2, max_size=14).map(lambda s: f"m{s}")
_e_KEYS = st.text(alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=8,
                  max_size=20).map(lambda s: f"sk-{s}")
# Entries resolution must skip: not a mapping, no provider, no model, empty provider/model.
_e_JUNK = st.one_of(
    st.sampled_from(["not-a-mapping", 7, None, ["custom", "m"]]),
    _e_NAMES.map(lambda m: {"model": m}),
    st.sampled_from(["custom", "openrouter"]).map(lambda p: {"provider": p}),
    _e_NAMES.map(lambda m: {"provider": "", "model": m}),
    st.just({"provider": "custom", "model": ""}),
)


def _e_summary_requests(server: FakeLLMServer) -> list[dict[str, Any]]:
    return [r for r in server.requests if r["kind"] == "aux" and r["body"].get("messages")]


# -- E1. fallback-route resolution ------------------------------------------------------------------------------


@settings(max_examples=30, deadline=None)
@given(
    junk=st.lists(_e_JUNK, max_size=4),
    entry=st.one_of(st.none(), st.fixed_dictionaries(
        {"provider": st.sampled_from(["custom", "openrouter", "anthropic"]), "model": _e_NAMES},
        optional={
            "base_url": _e_NAMES.map(lambda h: f"https://{h}.invalid/v1"), "api_key": _e_KEYS,
            "timeout": st.one_of(st.integers(1, 900), st.floats(0.5, 900, allow_nan=False), st.just("abc")),
        },
    )),
    trailing=st.lists(st.fixed_dictionaries({"provider": st.just("custom"), "model": _e_NAMES}), max_size=2),
)
def test_e_fallback_chain_resolves_to_its_first_usable_entry(junk, entry, trailing):
    from agent.auxiliary_task_config import session_auxiliary_scope
    from agent.compaction.conversation_compression import resolve_compression_fallback_route

    chain = [*junk, *([entry] if entry is not None else []), *trailing]
    with session_auxiliary_scope({"compression": {"fallback_chain": chain}}):
        route = resolve_compression_fallback_route()

    usable = [(i, e) for i, e in enumerate(chain) if isinstance(e, dict) and e.get("provider") and e.get("model")]
    if not usable:
        assert route is None
        return
    index, first = usable[0]
    raw_timeout = first.get("timeout")
    want_timeout = None if raw_timeout is None or isinstance(raw_timeout, str) else float(raw_timeout)
    assert route is not None
    assert {k: route[k] for k in ("label", "provider", "model", "base_url", "api_key", "timeout")} == {
        "label": f"fallback_chain[{index}]({first['provider']})", "provider": first["provider"],
        "model": first["model"], "base_url": first.get("base_url"), "api_key": first.get("api_key"),
        "timeout": want_timeout,
    }


# -- E2. the pinned route at the summary call --------------------------------------------------------------------


@pytest.mark.parametrize("outcome", ["answers", "rejects", "times_out"])
@_e_SLOW
@given(model=_e_NAMES, key=_e_KEYS, marker=_e_NAMES, rows=_e_transcripts())
def test_e_pinned_route_reaches_the_wire_once_and_the_retry_routes_normally(e_llm, outcome, model, key, marker, rows):
    from agent.auxiliary_task_config import session_auxiliary_scope
    from agent.compaction.context_compressor import ContextCompressor, pin_summary_route

    main, fallback, _home = e_llm
    main.reset(aux=lambda _req: Text(_e_SUMMARY))
    gate, served = threading.Event(), threading.Event()

    def fallback_aux(_req: dict[str, Any]) -> Any:
        if outcome == "answers":
            return Text(_e_SUMMARY + " via-pinned")
        if outcome == "rejects":
            # An auth rejection reaches the compressor (no transport-level fallback), so its own main-model
            # retry is what runs next.
            return Error(401, "pinned route rejected the key")
        gate.wait(20)  # only the client's own route timeout can end this request early
        served.set()
        return Hang(seconds=0)

    fallback.reset(aux=fallback_aux)
    compressor = ContextCompressor(
        model=MODEL_ID, base_url=main.base_url, api_key="sk-fake-test", provider="custom", quiet_mode=True,
        config_context_length=100_000, summary_model_override="aux-summarizer",
    )
    route = {"provider": "custom", "model": model, "base_url": fallback.base_url, "api_key": key,
             "timeout": 1.0 if outcome == "times_out" else 45}
    try:
        with session_auxiliary_scope({"compression": {"extra_body": {"group_e_task": marker}}}):
            with pin_summary_route(dict(route)):
                summary = compressor._generate_summary(rows[:3])
            timed_out_early = not served.is_set()
            pinned_requests = _e_summary_requests(fallback)
            first_main = _e_summary_requests(main)
            again = compressor._generate_summary(rows[:3])  # no pin: the route was single-use
    finally:
        gate.set()

    assert summary
    [pinned] = pinned_requests
    assert (pinned["body"]["model"], pinned["auth"]) == (model, f"Bearer {key}")
    assert pinned["body"]["group_e_task"] == marker  # the summary call runs as the compression task
    if outcome == "answers":
        assert "via-pinned" in summary
        assert first_main == []
    else:
        # The next attempt went to the normal route, not back to the failed pinned one.
        [retry] = first_main
        assert retry["body"]["model"] == MODEL_ID and retry["auth"] != f"Bearer {key}"
        assert retry["body"]["group_e_task"] == marker
    if outcome == "rejects":
        # The compressor's main-model retry names the main runtime explicitly, with its own credential.
        assert retry["auth"] == "Bearer sk-fake-test"
    if outcome == "times_out":
        assert timed_out_early, "the pinned route's own timeout must end the call, not the server"
    # The next summary is unpinned: it stays on the primary server, on the summary model, or on the main model
    # once the compressor's own fallback to it latched.
    assert again and len(_e_summary_requests(fallback)) == 1
    assert _e_summary_requests(main)[-1]["body"]["model"] == (MODEL_ID if outcome == "rejects" else "aux-summarizer")


# -- E3. stall fallback through the host -------------------------------------------------------------------------

# cell -> (chain prefix resolution must skip, whether the host is handed a fence minter)
_e_JUNK_PREFIX = ["not-a-mapping", {"model": "orphan-model"}, {"provider": "custom"}, {"provider": "", "model": "m"}]
_e_STALL_CELLS = {
    "recover": (_e_JUNK_PREFIX, True), "no_chain": (_e_JUNK_PREFIX, False),
    "both_stall": ([], True), "exhausted": (_e_JUNK_PREFIX[:1], True),
    "extended": ([], False), "interrupted": ([], True), "race_bypass": (_e_JUNK_PREFIX[1:2], True),
    "race_gated": ([], False),
}


@dataclass
class _e_StallRun:
    out: list[dict[str, Any]]
    prompt: str
    timeouts: list[tuple]
    fences: list[Any]
    callers: list[str]
    minted: list[Any]
    cooldown_armed_at_retry: list[bool] = field(default_factory=list)


def _e_run_stall_cell(main, fallback, cell, rows, chain, mint) -> _e_StallRun:
    from agent.auxiliary_task_config import session_auxiliary_scope
    from agent.compaction.conversation_compression import (
        CompressionCommitFence,
        run_compress_context_with_progress_timeout,
    )
    from agent.interrupt_compat import request_hard_interrupt

    main.reset(aux=lambda _req: Hang(seconds=4))
    fallback.reset(aux=(lambda _req: Hang(seconds=4)) if cell == "both_stall" else (lambda _req: Text(_e_SUMMARY)))
    race = cell.startswith("race")
    with contextlib.ExitStack() as stack:
        agent, _store = stack.enter_context(_e_agent(main))
        owner = agent
        if cell == "interrupted":
            # The turn's owner was stopped while a hygiene worker (another agent) is stalled in its summary.
            owner, _owner_store = stack.enter_context(_e_agent(main, sid="group-e-owner"))
            assert request_hard_interrupt(owner, tool_reason="user stop")
        fences: list[Any] = []
        callers: list[str] = []
        minted: list[Any] = []
        armed: list[bool] = []
        primary_unwound = threading.Event()

        def attempt(fence: Any, caller: str, bypass: bool) -> tuple[list, str]:
            fences.append(fence)
            callers.append(caller)
            first = len(fences) == 1
            if first and cell == "extended":
                assert fence.extend_deadline(10.0)  # the summariser read the prompt: the deadline moved back
            if not first and race:
                assert primary_unwound.wait(10)
                compressor = agent.context_compressor
                armed.append(compressor._summary_failure_cooldown_until > time.monotonic())
            try:
                return agent._compress_context(list(rows), "sys", approx_tokens=100_000, commit_fence=fence,
                                               bypass_cooldown=bypass)
            finally:
                if first and race:
                    # The cancelled primary records its stall cooldown while unwinding (#112387).
                    agent.context_compressor.record_timeout_failure("stall_interrupted:group-e",
                                                                   failure_kind="stall_interrupted")
                    primary_unwound.set()

        def mint_fence() -> Any:
            fence = CompressionCommitFence()
            minted.append(fence)
            return fence

        timeouts: list[tuple] = []
        kwargs: dict[str, Any] = {}
        if mint:
            kwargs["new_fence"] = mint_fence
        if cell == "race_bypass":
            kwargs["fallback_worker"] = lambda fence: attempt(fence, "fallback_worker", True)
        ceiling = _e_IDLE if cell in ("exhausted", "extended") else 2.0
        with session_auxiliary_scope({"compression": {"fallback_chain": chain}}):
            out, prompt = run_compress_context_with_progress_timeout(
                worker=lambda fence: attempt(fence, "worker", False), messages=rows,
                system_prompt_fallback="degraded-prompt", idle_timeout_seconds=_e_IDLE,
                total_ceiling_seconds=ceiling, on_timeout=lambda *args: timeouts.append(args),
                telemetry_agent=owner, **kwargs,
            )
        return _e_StallRun(out, prompt, timeouts, fences, callers, minted, armed)


@pytest.mark.parametrize("cell", list(_e_STALL_CELLS))
@_e_SLOW
@given(rows=_e_transcripts(), model=_e_NAMES, key=_e_KEYS)
def test_e_an_aborted_stall_is_retried_once_on_the_fallback_chain_only_when_it_can_help(e_llm, cell, rows, model, key):
    main, fallback, _home = e_llm
    junk, mint = _e_STALL_CELLS[cell]
    entry = {"provider": "custom", "model": model, "base_url": fallback.base_url, "api_key": key,
             "timeout": 1.0 if cell == "both_stall" else 45}
    chain = list(junk) if cell == "no_chain" else [*junk, entry]
    original = [dict(r) for r in rows]

    run = _e_run_stall_cell(main, fallback, cell, rows, chain, mint)

    retried = cell not in ("no_chain", "exhausted", "interrupted")
    recovered = cell in ("recover", "extended", "race_bypass")
    primary = _e_summary_requests(main)
    pinned = _e_summary_requests(fallback)
    # The primary attempt is never pinned: whatever it sent went to the normal route.
    assert all(r["body"]["model"] == MODEL_ID for r in primary[:1])
    assert run.fences[0].is_cancelled, "the aborted attempt stays cancelled"
    assert len(run.fences) == (2 if retried else 1), "at most one fallback attempt, and only when it can help"
    if retried:
        retry_fence = run.fences[1]
        assert retry_fence is not run.fences[0]
        if mint:
            assert run.minted == [retry_fence], "the retry runs on the one fence the host published"
        assert retry_fence.deadline_monotonic == run.fences[0].deadline_monotonic, "no second total ceiling"
        assert run.callers[1] == ("fallback_worker" if cell == "race_bypass" else "worker")
    else:
        assert run.minted == []
    if cell in ("race_bypass", "race_gated"):
        assert run.cooldown_armed_at_retry == [True], "precondition: the primary armed its cooldown first"
    if recovered:
        [request] = pinned
        assert (request["body"]["model"], request["auth"]) == (model, f"Bearer {key}")
        assert run.out is not rows and len(run.out) < len(original)
        assert any(_e_SUMMARY.split("\n")[0] in str(m.get("content")) for m in run.out)
        assert run.prompt != "degraded-prompt" and run.timeouts == []
        return
    assert rows == original, "no message may be dropped or rewritten"
    if cell == "race_gated":
        assert pinned == [], "without the bypass the armed cooldown no-ops the same-turn retry"
        assert [m["content"] for m in run.out] == [m["content"] for m in original]
        return
    assert len(pinned) == (1 if cell == "both_stall" else 0)
    assert run.out is rows and run.prompt == "degraded-prompt"
    assert len(run.timeouts) == 1, "the degrade is reported exactly once"


# -- E4. worker isolation ----------------------------------------------------------------------------------------


@dataclass
class _e_MutatingEngine(ContextEngine):
    """A plugin engine that rewrites its input list in place, then blocks until released."""

    started: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)
    mutated: list[list[dict[str, Any]]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.compression_count = 0

    @property
    def name(self) -> str:
        return "group-e-mutating-engine"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        return None

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        try:
            messages[:] = [{"role": "assistant", "content": "ENGINE GARBAGE"}]
            self.mutated.append(messages)
            self.started.set()
            assert self.release.wait(30)
            return messages
        finally:
            self.finished.set()


_e_HARD_CEILING = {"compression": {"context_timeout_seconds": 0, "context_hard_ceiling_seconds": 1.0}}


def _e_admitted() -> int:
    from agent.compaction import conversation_compression as cc

    with cc._compress_admission_lock:
        return cc._compress_admitted_count


@_e_SLOW
@given(count=st.integers(min_value=3, max_value=30), text=st.text(min_size=1, max_size=40))
def test_e_a_timed_out_in_place_engine_never_touches_the_live_transcript(e_llm, count, text):
    main, _fallback, home = e_llm
    home.point_to_llm(main, extra_config=_e_HARD_CEILING)
    engine = _e_MutatingEngine()
    with _e_agent(main) as (agent, store):
        agent.context_compressor = engine
        live = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} {text}"} for i in range(count)]
        baseline = copy.deepcopy(live)
        try:
            returned, _prompt = agent._compress_context(live, "sys", approx_tokens=120_000)
            # The host gave up while the engine is still blocked inside compress.
            assert engine.started.is_set() and not engine.finished.is_set()
            assert returned is live and live == baseline
            assert agent._last_compression_timed_out is True
            [mutated] = engine.mutated
            assert mutated is not live, "the engine was handed a snapshot, not the caller's list"
        finally:
            engine.release.set()
        assert engine.finished.wait(10)
        wait_until(lambda: store.coordination.get_compression_lock_holder(session_id=_e_SID) is None,
                   what="the late worker unwound")
        assert live == baseline, "a late worker never publishes into the caller's list"


@_e_SLOW
@given(rows=_e_transcripts())
def test_e_a_timed_out_owner_returns_its_pool_slot_while_the_provider_is_still_blocked(e_llm, rows):
    main, _fallback, home = e_llm
    home.point_to_llm(main, extra_config=_e_HARD_CEILING)
    wait_until(lambda: _e_admitted() == 0, what="no compression owner left over from an earlier test")
    gate, served = threading.Event(), threading.Event()

    def blocked_summary(_req: dict[str, Any]) -> Any:
        gate.wait(20)
        served.set()
        return Hang(seconds=0)

    main.reset(aux=blocked_summary)
    try:
        with _e_agent(main) as (agent, _store):
            returned, _prompt = agent._compress_context(rows, "sys", approx_tokens=120_000)
            assert returned is rows
            assert len(_e_summary_requests(main)) == 1 and not served.is_set()
            wait_until(lambda: _e_admitted() == 0, what="the timed-out owner released its pool slot")
            assert not served.is_set(), "the slot came back while the provider stream was still blocked"
    finally:
        gate.set()


# -- E5. stale holder after a host timeout -----------------------------------------------------------------------


class _e_GatedCompressor(ContextCompressor):
    """The shipped compressor behind a slow entry: ``compress`` waits on ``release`` and then runs unchanged."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.started, self.release, self.returned = threading.Event(), threading.Event(), threading.Event()

    def compress(self, messages, *args, **kwargs):
        self.started.set()
        assert self.release.wait(30)
        try:
            return super().compress(messages, *args, **kwargs)
        finally:
            self.returned.set()


@_e_SLOW
@given(rows=_e_transcripts(), holder=_e_NAMES.map(lambda n: f"pid:{n}:contender"), durable=_e_NAMES,
       pre_armed=st.booleans())
def test_e_a_released_stale_worker_cannot_touch_the_new_holders_lease_rows_or_cooldown(
    e_llm, rows, holder, durable, pre_armed,
):
    from agent.compaction.conversation_compression import run_compress_context_with_progress_timeout

    main, _fallback, _home = e_llm
    main.reset(aux=lambda _req: Text(_e_SUMMARY))
    seed = [{"role": "user", "content": f"original durable {durable}"}]
    with _e_agent(main, seed=seed, platform="telegram") as (agent, store):
        engine = _e_GatedCompressor(model=MODEL_ID, base_url=main.base_url, api_key="sk-fake-test",
                                    provider="custom", quiet_mode=True, config_context_length=128_000)
        agent.context_compressor = engine
        agent._compression_feasibility_checked = True
        if pre_armed:
            engine.record_timeout_failure("stall_interrupted:group-e", failure_kind="stall_interrupted")
        cooldown_before = engine._summary_failure_cooldown_until
        unwound = threading.Event()

        def worker(fence: Any) -> tuple[list, str]:
            try:
                return agent._compress_context(rows, "sys", approx_tokens=120_000, commit_fence=fence,
                                               bypass_cooldown=pre_armed)
            finally:
                unwound.set()

        try:
            out, _prompt = run_compress_context_with_progress_timeout(
                worker=worker, messages=rows, system_prompt_fallback="fallback",
                idle_timeout_seconds=0.6, total_ceiling_seconds=1.2,
            )
            assert out is rows
            assert engine.started.is_set() and not engine.release.is_set()
            lock = store.coordination
            # Another compressor takes the durable lease while the old summary is still blocked.
            assert wait_until(lambda: lock.try_acquire_compression_lock(session_id=_e_SID, holder=holder,
                                                                        ttl_seconds=60),
                              what="the timed-out holder's lease to be released")
            assert lock.get_compression_lock_holder(session_id=_e_SID) == holder
            rows_before = conversation(store, _e_SID)
            requests_before = len(main.requests)
        finally:
            engine.release.set()
        assert unwound.wait(10) and engine.returned.wait(10)

        assert lock.get_compression_lock_holder(session_id=_e_SID) == holder, "the stale worker released the new lease"
        assert conversation(store, _e_SID) == rows_before, "the stale worker published rows"
        assert agent.session_id == _e_SID
        assert engine._summary_failure_cooldown_until == cooldown_before, "the stale worker touched the cooldown"
        assert len(main.requests) == requests_before, "the stale worker paid for a summary after the cancel"
        lock.release_compression_lock(session_id=_e_SID, holder=holder)
