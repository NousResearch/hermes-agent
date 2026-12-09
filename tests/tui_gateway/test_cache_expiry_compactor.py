"""TUI / Desktop owner of cache-edge compaction and offload: the ticker compacts an idle session at the end
of its keep-alive budget through the manual-compress choke point (automatic trigger), or offloads its old
tool output once the cache is over, and never touches a session whose turn is running."""

import threading

import pytest


@pytest.fixture
def server(monkeypatch):
    from tui_gateway import server as srv

    monkeypatch.setattr(srv, "_emit", lambda *a, **k: None)
    monkeypatch.setattr(srv, "_get_usage", lambda agent: {})
    monkeypatch.setattr(srv, "_session_uses_compute_host", lambda session: False)
    monkeypatch.setattr(srv, "_require_transcript_owner", lambda session: None)
    monkeypatch.setattr(srv, "_drain_queued_prompt", lambda *a, **k: False)
    return srv


class _Edge:
    """The warmer surface the owners read: ``claim_edge`` answers *action* and records each claim."""

    def __init__(self, action="compact", on_claim=None):
        self.action, self.claims, self.on_claim = action, [], on_claim

    def claim_edge(self, *, releasing=False, now=None):
        self.claims.append(releasing)
        if self.on_claim is not None:
            self.on_claim()
        return self.action


class _Agent:
    session_id = "sid-1"

    def __init__(self, action="compact"):
        self.calls = []
        self._prompt_cache_warmer = _Edge(action)

    def _compress_context(self, messages, system_message, **kwargs):
        self.calls.append(kwargs)
        return [messages[0], messages[-1]], "prompt"


def _session(agent, *, running=False):
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(8)]
    return {"agent": agent, "history_lock": threading.Lock(), "history": history, "history_version": 3,
            "running": running, "session_key": "sid-1", "cwd": "."}


def test_idle_due_session_compacts_with_the_cache_expiry_trigger_and_running_one_is_skipped(server, monkeypatch):
    idle_agent, busy_agent = _Agent(), _Agent()
    idle, busy = _session(idle_agent), _session(busy_agent, running=True)
    monkeypatch.setattr(server, "_sessions", {"idle": idle, "busy": busy})

    for job in server._cache_expiry_tick():
        job.result(timeout=10)

    assert busy_agent.calls == [] and len(busy["history"]) == 8
    assert [(c["trigger"], c["force"]) for c in idle_agent.calls] == [("cache_expiry", False)]
    assert len(idle["history"]) == 2 and idle["history_version"] == 4
    assert idle["running"] is False  # the busy claim is released for the next prompt


def test_a_slow_summary_does_not_delay_another_due_session_and_is_never_run_twice(server, monkeypatch):
    """Each due session compacts in its own job: a summary that runs for minutes must not hold the
    next chat past its window, and a tick while it runs never claims that session again."""
    release, slow_started, fast_done = threading.Event(), threading.Event(), threading.Event()
    slow_returned = threading.Event()

    class _Slow(_Agent):
        def _compress_context(self, messages, system_message, **kwargs):
            slow_started.set()
            try:
                assert release.wait(timeout=5)
                return super()._compress_context(messages, system_message, **kwargs)
            finally:
                slow_returned.set()

    class _Fast(_Agent):
        def _compress_context(self, messages, system_message, **kwargs):
            fast_done.set()
            return super()._compress_context(messages, system_message, **kwargs)

    slow_agent, fast_agent = _Slow(), _Fast()
    slow, fast = _session(slow_agent), _session(fast_agent)
    monkeypatch.setattr(server, "_sessions", {"slow": slow, "fast": fast})
    jobs = list(server._cache_expiry_tick())
    try:
        assert not slow_returned.is_set()  # the tick returned while the slow summary still runs
        assert slow_started.wait(timeout=10)
        assert fast_done.wait(timeout=10)  # started while the slow summary is still running
        slow["running"] = False  # even if the busy flag were missed, the in-flight sid is skipped
        jobs += list(server._cache_expiry_tick())
    finally:
        release.set()
        for job in jobs:
            job.result(timeout=10)
    assert len(slow_agent.calls) == 1
    assert len(slow["history"]) == 2 and len(fast["history"]) == 2


def test_a_job_queued_behind_busy_slots_never_compacts_a_chat_closed_meanwhile(server, monkeypatch):
    """The job holds the session dict while it waits for a summary slot; the user closes the chat
    (``_pop_session_by_id`` sets ``_closing``). The busy claim refuses it: nothing is summarized."""
    agent = _Agent()
    session = _session(agent)
    monkeypatch.setattr(server, "_sessions", {"s": session})
    gate = threading.Event()
    held = [server._cache_expiry_submit(gate.wait, 10) for _ in range(server._CACHE_EXPIRY_CONCURRENCY)]
    try:
        (job,) = server._cache_expiry_tick()
        with server._sessions_lock:  # what a close does as it unregisters the chat
            server._sessions.pop("s")
            session["_closing"] = True
    finally:
        gate.set()
    for blocker in held:
        blocker.result(timeout=10)
    job.result(timeout=10)
    assert agent.calls == [] and len(session["history"]) == 8 and session["running"] is False


def test_due_sessions_past_the_workers_wait_in_the_queue_not_on_threads(server, monkeypatch):
    """Kshitij #6: the ticker never starts a thread per due chat; at most the worker bound exist."""
    gate = threading.Event()

    class _Blocked(_Agent):
        def _compress_context(self, messages, system_message, **kwargs):
            assert gate.wait(timeout=10)
            return super()._compress_context(messages, system_message, **kwargs)

    monkeypatch.setattr(server, "_sessions", {f"s{i}": _session(_Blocked()) for i in range(8)})
    before = {t.ident for t in threading.enumerate()}
    try:
        jobs = server._cache_expiry_tick()
        assert len(jobs) == 8
        started = [t for t in threading.enumerate() if t.ident not in before]
        assert len(started) <= server._CACHE_EXPIRY_CONCURRENCY
    finally:
        gate.set()
    for job in jobs:
        job.result(timeout=10)


def test_a_chat_past_its_window_is_offloaded_by_the_ticker(server, monkeypatch):
    """Ruling F: no compaction due, the cache is over: the owner offloads old tool output right then."""
    import agent.turn_proactive_prune as prune

    monkeypatch.setattr(prune, "offload_cold_history",
                        lambda agent, history, task_id=None: [*history[:-1], {"role": "assistant", "content": "stub"}])
    agent = _Agent("offload")
    session = _session(agent)
    monkeypatch.setattr(server, "_sessions", {"s": session})
    for job in server._cache_expiry_tick():
        job.result(timeout=10)
    assert agent.calls == []  # no summary
    assert session["history"][-1]["content"] == "stub" and session["history_version"] == 4
    assert session["running"] is False


def test_the_idle_reaper_compacts_a_due_chat_before_it_closes_it(server, monkeypatch):
    """A budget ends at its keep-alives or at the release: the TTL reaper's close of a chat whose step 2 is
    due compacts it first (nothing is warmed after a release), then closes it."""
    order = []
    monkeypatch.setattr(server, "_close_session_by_id", lambda sid, **kw: order.append(("closed", sid)))
    monkeypatch.setattr(server, "_session_is_reapable", lambda sid, session: True)
    agent = _Agent()
    agent._prompt_cache_warmer.on_claim = lambda: order.append("claimed")
    session = _session(agent)
    monkeypatch.setattr(server, "_sessions", {"s": session})

    job = server._compact_then_close("s", session, end_reason="idle_timeout")
    assert job is not None
    job.result(timeout=10)
    assert agent._prompt_cache_warmer.claims == [True]  # claimed as a release

    assert [c["trigger"] for c in agent.calls] == ["cache_expiry"] and len(session["history"]) == 2
    assert order == ["claimed", ("closed", "s")]


def test_the_session_cap_defers_only_the_excess_and_never_overshoots(server, monkeypatch):
    """Three reapable chats over a cap of 2, each due at release: one slow release-time compaction must
    count as the close the cap needs, so the cap loop stops there and closes nothing else."""
    release = threading.Event()
    monkeypatch.setattr(server, "_max_live_sessions", lambda: 2)
    monkeypatch.setattr(server, "_session_is_reapable", lambda sid, session: True)

    class _Slow(_Agent):
        def _compress_context(self, messages, system_message, **kwargs):
            assert release.wait(timeout=10)
            return super()._compress_context(messages, system_message, **kwargs)

    sessions = {}
    for i in range(3):
        session = _session(_Slow())
        session["last_active"] = float(i)
        sessions[f"s{i}"] = session
    monkeypatch.setattr(server, "_sessions", sessions)
    closed = []

    def close(sid, *, end_reason, predicate=None):
        with server._sessions_lock:
            current = server._sessions.get(sid)
            if current is None or (predicate is not None and not predicate(current)):
                return False
            server._sessions.pop(sid)
        closed.append(sid)
        return True
    monkeypatch.setattr(server, "_close_session_by_id", close)
    started, jobs = [], []
    real = server._compact_then_close

    def deferred(sid, s, **kw):
        started.append(sid)
        job = real(sid, s, **kw)
        jobs.append(job)
        return job
    monkeypatch.setattr(server, "_compact_then_close", deferred)

    server._enforce_session_cap()
    assert started == ["s0"] and closed == []  # the deferred close already covers the one excess chat
    release.set()
    for job in jobs:
        job.result(timeout=10)
    assert closed == ["s0"] and sorted(server._sessions) == ["s1", "s2"]


@pytest.mark.parametrize("state", ["running", "closing", "in_flight", "compute_host", "not_due"])
def test_cache_tick_checks_eligibility_before_claiming(server, monkeypatch, state):
    session = _session(_Agent())
    monkeypatch.setattr(server, "_sessions", {"s": session})
    monkeypatch.setattr(server, "_cache_expiry_in_flight", {"s"} if state == "in_flight" else set())
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda s: state == "compute_host")
    session["running"], session["_closing"] = state == "running", state == "closing"
    edge = session["agent"]._prompt_cache_warmer
    edge.action = None
    assert server._cache_expiry_tick() == []
    assert len(edge.claims) == (1 if state == "not_due" else 0)


def test_finalized_chat_refuses_the_compression_claim(server):
    from tui_gateway.session_compression import CompressionBusy

    session = _session(_Agent())
    session["_finalized"] = True
    with pytest.raises(CompressionBusy, match="session closed"):
        with server._manual_compress_turn("s", session):
            pytest.fail("a finalized chat was admitted")
    assert not session["running"]


def test_offload_preserves_a_history_edit_during_the_prune(server, monkeypatch):
    import agent.turn_proactive_prune as prune

    session = _session(_Agent())
    edited = [{"role": "user", "content": "new edit"}]

    def offload(agent, history, task_id):
        session["history"], session["history_version"] = edited, 4
        return [{"role": "assistant", "content": "stale offload"}]

    monkeypatch.setattr(prune, "offload_cold_history", offload)
    server._offload_expired_cache("s", session)
    assert session["history"] is edited and session["history_version"] == 4
    assert not session["running"]


def test_disabling_cap_while_a_release_is_queued_preserves_the_chat(server, monkeypatch):
    release, started = threading.Event(), threading.Event()

    class Slow(_Agent):
        def _compress_context(self, messages, system_message, **kwargs):
            started.set()
            assert release.wait(timeout=10)
            return super()._compress_context(messages, system_message, **kwargs)

    cap = [2]
    monkeypatch.setattr(server, "_max_live_sessions", lambda: cap[0])
    monkeypatch.setattr(server, "_session_is_reapable", lambda *a: True)
    monkeypatch.setattr(server, "_cache_expiry_releasing", set())
    monkeypatch.setattr(server, "_sessions", {f"s{i}": _session(Slow()) for i in range(3)})
    closed, jobs = [], []
    real = server._compact_then_close

    def defer(sid, session, **kw):
        job = real(sid, session, **kw)
        jobs.append(job)
        return job

    def close(sid, *, predicate=None, **kw):
        with server._sessions_lock:
            if predicate is not None and not predicate(server._sessions[sid]):
                return False
            closed.append(sid)
            server._sessions.pop(sid)
        return True

    monkeypatch.setattr(server, "_compact_then_close", defer)
    monkeypatch.setattr(server, "_close_session_by_id", close)
    try:
        server._enforce_session_cap()
        assert started.wait(timeout=10)
        cap[0] = 0
    finally:
        release.set()
        for job in jobs:
            if job is not None:
                job.result(timeout=10)
    assert not closed and len(server._sessions) == 3


def test_a_reaper_close_of_a_chat_queued_behind_busy_slots_waits_for_its_compaction(server, monkeypatch):
    """The ticker queued this chat's job behind three busy summaries; the idle reaper reaching it must
    not close it first (the queued job would see ``_closing`` and drop the compaction): it closes after."""
    order = []
    agent = _Agent()
    session = _session(agent)
    monkeypatch.setattr(server, "_sessions", {"s": session})
    monkeypatch.setattr(server, "_session_is_reapable", lambda sid, s: True)

    def close(sid, *, end_reason, predicate=None):
        with server._sessions_lock:
            current = server._sessions.get(sid)
            if current is None or (predicate is not None and not predicate(current)):
                return False
            server._sessions.pop(sid)
            current["_closing"] = True
        order.append(("closed", len(session["history"])))
        return True

    monkeypatch.setattr(server, "_close_session_by_id", close)
    gate = threading.Event()
    held = [server._cache_expiry_submit(gate.wait, 10) for _ in range(server._CACHE_EXPIRY_CONCURRENCY)]
    try:
        (queued,) = server._cache_expiry_tick()
        release = server._compact_then_close("s", session, end_reason="idle_timeout")
        assert release is not None and order == []  # the caller must not close it now
    finally:
        gate.set()
    for job in (*held, queued, release):
        job.result(timeout=10)
    assert [c["trigger"] for c in agent.calls] == ["cache_expiry"]
    assert order == [("closed", 2)]  # compacted first, then closed
    assert agent._prompt_cache_warmer.claims == [False]  # the queued claim stands; no second claim


def _edge_state(server, monkeypatch):
    monkeypatch.setattr(server, "_cache_expiry_in_flight", set())
    monkeypatch.setattr(server, "_cache_expiry_after", {})
    monkeypatch.setattr(server, "_cache_expiry_releasing", set())
    closed = []
    monkeypatch.setattr(server, "_close_session_by_id", lambda sid, **kw: closed.append(sid) or True)
    return closed


def _raise(*_args, **_kwargs):
    raise RuntimeError("state.db")


def test_a_reap_between_the_claim_and_the_queued_job_waits_behind_it(server, monkeypatch):
    """The tick claims a session's edge, then a reaper runs before the job is queued: the claim is
    already in flight, so the release waits behind the job instead of closing the session under it."""
    session = _session(_Agent())
    monkeypatch.setattr(server, "_sessions", {"s": session})
    closed = _edge_state(server, monkeypatch)

    (picked,) = server._cache_expiry_candidates()  # claimed; the tick has not queued its job yet
    assert picked[0] == "s" and "s" in server._cache_expiry_in_flight
    waiter = server._compact_then_close("s", session, end_reason="idle")
    assert waiter is not None and closed == []
    server._cache_expiry_job("s", session, picked[2])
    waiter.result(timeout=10)
    assert closed == ["s"] and session["agent"].calls, "the claimed compaction ran before the close"


def test_a_reap_while_the_ticker_is_inside_its_claim_waits_behind_the_job(server, monkeypatch):
    """Greptile: the ticker can pause inside ``claim_edge`` itself. The edge is reserved before the claim,
    so a reaper running then waits behind the job, and its own claim is never tried."""
    closed, waiter = _edge_state(server, monkeypatch), []
    agent = _Agent()
    session = _session(agent)
    monkeypatch.setattr(server, "_sessions", {"s": session})
    agent._prompt_cache_warmer.on_claim = lambda: waiter.append(
        server._compact_then_close("s", session, end_reason="idle"))  # the reaper, mid-claim

    (picked,) = server._cache_expiry_candidates()
    assert closed == [] and waiter[0] is not None
    assert agent._prompt_cache_warmer.claims == [False], "the reaper claimed too"
    server._cache_expiry_job("s", session, picked[2])
    waiter[0].result(timeout=10)
    assert agent.calls and closed == ["s"] and server._cache_expiry_in_flight == set()


def test_a_claim_that_answers_nothing_leaves_the_edge_free(server, monkeypatch):
    _edge_state(server, monkeypatch)
    agent = _Agent(action=None)
    monkeypatch.setattr(server, "_sessions", {"s": _session(agent)})
    assert server._cache_expiry_candidates() == []
    assert server._cache_expiry_in_flight == set()
    assert server._compact_then_close("s", _session(agent), end_reason="idle") is None
    assert server._cache_expiry_in_flight == set()
    agent._prompt_cache_warmer.action = "compact"  # the edge comes due later: the next tick still claims it
    assert [(sid, action) for sid, _s, action in server._cache_expiry_candidates()] == [("s", "compact")]


def test_a_reaper_behind_a_tick_claim_that_answers_nothing_still_compacts_at_release(server, monkeypatch):
    """The tick claims a chat still warming (nothing due yet) while a reaper releases it; at release the
    edge is due (``claim_edge(releasing=True)``). The reaper waits behind the tick's claim, then makes
    its own release-time claim, so the chat is compacted before it is closed."""
    closed, waiter = _edge_state(server, monkeypatch), []

    class _Warming(_Edge):
        def claim_edge(self, *, releasing=False, now=None):
            self.claims.append(releasing)
            if not releasing:
                waiter.append(server._compact_then_close("s", session, end_reason="idle"))  # the reaper
                return None
            return "compact"

    agent = _Agent()
    agent._prompt_cache_warmer = _Warming()
    session = _session(agent)
    monkeypatch.setattr(server, "_sessions", {"s": session})

    assert server._cache_expiry_candidates() == []
    waiter[0].result(timeout=10)
    assert agent._prompt_cache_warmer.claims == [False, True]
    assert [c["trigger"] for c in agent.calls] == ["cache_expiry"], "evicted without its summary"
    assert closed == ["s"] and server._cache_expiry_in_flight == set()


def test_a_claim_that_raises_does_not_strand_the_edges_the_tick_already_reserved(server, monkeypatch):
    _edge_state(server, monkeypatch)
    failing = _Agent()
    failing._prompt_cache_warmer.on_claim = _raise
    monkeypatch.setattr(server, "_sessions", {"a": _session(_Agent()), "b": _session(failing)})

    picked = server._cache_expiry_candidates()
    assert [(sid, action) for sid, _s, action in picked] == [("a", "compact")]
    assert server._cache_expiry_in_flight == {"a"}  # only the edge whose job is about to be queued
    server._cache_expiry_job(*picked[0])
    assert server._cache_expiry_in_flight == set()


def test_a_reaper_behind_another_reapers_empty_release_claim_closes_without_claiming_again(server, monkeypatch):
    """Two reapers (the idle sweep and the session cap timer) release one session: the first one's
    release-time claim answers nothing, so the second, waiting behind it, closes and claims nothing."""
    closed, waiter = _edge_state(server, monkeypatch), []
    agent = _Agent(action=None)
    session = _session(agent)
    monkeypatch.setattr(server, "_sessions", {"s": session})
    agent._prompt_cache_warmer.on_claim = lambda: waiter.append(
        server._compact_then_close("s", session, end_reason="lru_evict"))

    assert server._compact_then_close("s", session, end_reason="idle_timeout") is None  # caller closes now
    waiter[0].result(timeout=10)
    assert agent._prompt_cache_warmer.claims == [True], "the waiting reaper claimed the edge again"
    assert agent.calls == [] and closed == ["s"]
    assert server._cache_expiry_in_flight == set()


def test_a_reaper_whose_handed_back_claim_raises_still_closes(server, monkeypatch):
    closed, waiter = _edge_state(server, monkeypatch), []

    class _Warming(_Edge):
        def claim_edge(self, *, releasing=False, now=None):
            if releasing:
                raise RuntimeError("state.db")
            waiter.append(server._compact_then_close("s", session, end_reason="idle"))

    agent = _Agent()
    agent._prompt_cache_warmer = _Warming()
    session = _session(agent)
    monkeypatch.setattr(server, "_sessions", {"s": session})

    assert server._cache_expiry_candidates() == []
    assert waiter[0].result(timeout=10) is None
    assert closed == ["s"] and server._cache_expiry_in_flight == set()


def test_a_reapers_own_claim_that_raises_hands_the_close_back_to_the_caller(server, monkeypatch):
    closed = _edge_state(server, monkeypatch)
    agent = _Agent()
    agent._prompt_cache_warmer.on_claim = _raise
    session = _session(agent)
    monkeypatch.setattr(server, "_sessions", {"s": session})

    assert server._compact_then_close("s", session, end_reason="idle") is None  # the caller closes now
    assert server._cache_expiry_in_flight == set() and server._cache_expiry_releasing == set()
    assert closed == [] and agent.calls == []


def test_a_job_the_tick_cannot_queue_releases_the_edges_still_reserved(server, monkeypatch):
    _edge_state(server, monkeypatch)
    monkeypatch.setattr(server, "_sessions", {s: _session(_Agent()) for s in ("a", "b", "c")})
    queued = []

    def _submit(job, sid, *args):  # a's job is queued; b's cannot be (no thread for a worker)
        if queued:
            raise RuntimeError("can't start new thread")
        queued.append(sid)

    monkeypatch.setattr(server, "_cache_expiry_submit", _submit)
    with pytest.raises(RuntimeError):
        server._cache_expiry_tick()
    assert queued == ["a"]
    assert server._cache_expiry_in_flight == {"a"}, "b and c stay reserved for good, or a lost its edge"


def _unstartable_workers(server, monkeypatch, alive):
    import queue

    from agent import memory_provider

    class _Unstartable:
        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(server, "_cache_expiry_queue", queue.SimpleQueue())
    monkeypatch.setattr(server, "_cache_expiry_workers", list(alive))
    monkeypatch.setattr(memory_provider, "spawn_context_thread", lambda *a, **k: _Unstartable())


def test_with_no_worker_alive_a_worker_that_cannot_start_queues_nothing_and_takes_no_slot(server, monkeypatch):
    _unstartable_workers(server, monkeypatch, alive=[])
    with pytest.raises(RuntimeError):
        server._cache_expiry_submit(print, "job")
    assert server._cache_expiry_workers == [], "a worker that never started holds a pool slot"
    assert server._cache_expiry_queue.empty(), "a job no worker can run was queued"


def test_a_live_worker_still_gets_the_job_when_another_cannot_start(server, monkeypatch):
    live = object()
    _unstartable_workers(server, monkeypatch, alive=[live])
    future = server._cache_expiry_submit(print, "job")
    assert server._cache_expiry_workers == [live]
    queued, _job, args = server._cache_expiry_queue.get_nowait()
    assert queued is future and not future.cancelled() and args == ("job",)


def test_a_release_job_that_cannot_be_queued_closes_as_without_a_claim(server, monkeypatch):
    closed, waiter = _edge_state(server, monkeypatch), []
    monkeypatch.setattr(server, "_cache_expiry_submit", _raise)
    agent = _Agent()
    session = _session(agent)
    monkeypatch.setattr(server, "_sessions", {"s": session})
    assert server._compact_then_close("s", session, end_reason="idle") is None  # the caller closes now
    assert server._cache_expiry_in_flight == set() and server._cache_expiry_releasing == set()

    class _Warming(_Edge):  # handed back: the ticker's claim answers nothing, the release's job is not queued
        def claim_edge(self, *, releasing=False, now=None):
            if releasing:
                return "compact"
            waiter.append(server._compact_then_close("s", session, end_reason="idle"))

    agent._prompt_cache_warmer = _Warming()
    assert server._cache_expiry_candidates() == []
    assert waiter[0].result(timeout=10) is None and closed == ["s"]
    assert server._cache_expiry_in_flight == set() and server._cache_expiry_releasing == set()


def test_a_tick_while_a_reaper_is_inside_its_release_claim_leaves_the_edge_to_it(server, monkeypatch):
    """The mirror case: the reaper reserves before its own ``claim_edge(releasing=True)``, so a tick
    running meanwhile skips the session instead of claiming the same edge twice."""
    _edge_state(server, monkeypatch)
    agent = _Agent()
    session = _session(agent)
    monkeypatch.setattr(server, "_sessions", {"s": session})
    ticked = []
    agent._prompt_cache_warmer.on_claim = lambda: ticked.extend(server._cache_expiry_candidates())

    job = server._compact_then_close("s", session, end_reason="idle")
    assert job is not None and ticked == []
    assert agent._prompt_cache_warmer.claims == [True], "the tick claimed the reaper's edge too"
    job.result(timeout=10)
