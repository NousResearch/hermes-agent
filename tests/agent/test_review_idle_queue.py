"""Deferred background review on the managed local runtime.

Behavior contracts for agent/review_idle_queue.py and the decision
wrapper in run_agent.AIAgent._spawn_background_review:

- defer: auto + review runtime == managed local  -> queued, not spawned
- defer: never, or non-managed runtime, or /refine -> immediate spawn
- queue coalesces per session (newest snapshot wins, age preserved)
- dispatch requires sustained process-quiet AND server idle
- aged-out items dispatch regardless of idleness (delay, never lose)
- preempted deferred reviews requeue with a bounded attempt cap
"""

import threading
import types

import pytest

from agent.review_idle_queue import (
    ReviewIdleQueue,
    _IDLE_SETTLE_S,
    defer_max_age_s,
    defer_mode,
)


# ── config parsing ───────────────────────────────────────────────


def test_defer_mode_values():
    assert defer_mode(None) == "auto"
    assert defer_mode({}) == "auto"
    assert defer_mode({"defer": "auto"}) == "auto"
    assert defer_mode({"defer": "never"}) == "never"
    assert defer_mode({"defer": "NEVER"}) == "never"
    # Unknown values fall back to auto (the safe, documented default).
    assert defer_mode({"defer": "sometimes"}) == "auto"
    assert defer_mode({"defer": 3}) == "auto"


def test_defer_max_age_parsing():
    default = defer_max_age_s(None)
    assert default > 0
    assert defer_max_age_s({"defer_max_age_s": 120}) == 120.0
    assert defer_max_age_s({"defer_max_age_s": "600"}) == 600.0
    # Nonsense and non-positive fall back to the default.
    assert defer_max_age_s({"defer_max_age_s": "soon"}) == default
    assert defer_max_age_s({"defer_max_age_s": 0}) == default
    assert defer_max_age_s({"defer_max_age_s": -5}) == default


# ── queue harness ────────────────────────────────────────────────


class _FakeAgent:
    def __init__(self):
        self.spawned = []
        self.session_id = "sess-x"

    def _spawn_background_review_now(self, **kwargs):
        self.spawned.append(kwargs)


def _make_queue(now=None, server_idle=True):
    q = ReviewIdleQueue()
    clock = {"t": 0.0}
    if now is None:
        q._now = lambda: clock["t"]
    else:
        q._now = now
    q._server_idle = lambda: server_idle
    # Never start the real dispatcher thread in unit tests.
    q._ensure_thread = lambda: None
    return q, clock


def test_discard_drops_only_the_item_its_dispatch_still_owns():
    """A fenced plugin fork releases its slot; a newer item that replaced it stays queued."""
    q, _clock = _make_queue()
    agent = _FakeAgent()
    first, second = (lambda: None), (lambda: None)
    q.enqueue(agent, "s1", {"task_cfg": {}}, dispatch=first)
    q.discard("s1", first)
    assert q.pending_count() == 0
    q.enqueue(agent, "s1", {"task_cfg": {}}, dispatch=first)
    q.enqueue(agent, "s1", {"task_cfg": {}}, dispatch=second)
    q.discard("s1", first)
    assert q.pending_count() == 1 and q._pending["s1"].dispatch is second


def test_enqueue_coalesces_per_session_newest_wins_oldest_age():
    q, clock = _make_queue()
    agent = _FakeAgent()

    clock["t"] = 100.0
    q.enqueue(agent, "s1", {"messages_snapshot": ["old"], "task_cfg": {}})
    clock["t"] = 200.0
    q.enqueue(agent, "s1", {"messages_snapshot": ["new"], "task_cfg": {}})
    q.enqueue(agent, "s2", {"messages_snapshot": ["other"], "task_cfg": {}})

    assert q.pending_count() == 2
    with q._lock:
        item = q._pending["s1"]
    # Newest snapshot won, but the age clock kept the ORIGINAL enqueue
    # time so a busy session cannot push its own age-out forever.
    assert item.kwargs["messages_snapshot"] == ["new"]
    assert item.enqueued_at == 100.0


def test_merged_reviews_keep_both_scopes_the_newest_snapshot_and_the_retry_cap(monkeypatch):
    """A preempted memory review stops after three retries even when each one meets a new skill review."""
    from run_agent import AIAgent

    q, _clock = _make_queue()
    monkeypatch.setattr("agent.review_idle_queue.QUEUE", q)
    monkeypatch.setattr("run_agent._review_should_defer", lambda agent, cfg: True)
    monkeypatch.setattr("run_agent._review_queue_key", lambda agent: "s1")
    preempted = types.SimpleNamespace(cancel_requested=threading.Event())
    preempted.cancel_requested.set()
    agent = types.SimpleNamespace(_REVIEW_REQUEUE_MAX_ATTEMPTS=AIAgent._REVIEW_REQUEUE_MAX_ATTEMPTS)
    running = {"messages_snapshot": ["turn 0"], "review_memory": True, "review_skills": False}
    retries = []
    for n in range(1, 6):
        q.enqueue(agent, "s1", {"messages_snapshot": [f"turn {n}"], "review_memory": False, "review_skills": True})
        attempts = running.get("_requeue_attempts", 0) + 1
        AIAgent._maybe_requeue_preempted_review(agent, preempted, {**running, "_requeue_attempts": attempts})
        running = q._pending.pop("s1").kwargs
        if not running["review_memory"]:
            break
        assert running["messages_snapshot"] == [f"turn {n}"] and running["review_skills"]
        retries.append(running["_requeue_attempts"])
    assert retries == [1, 2, 3]


def test_dispatch_waits_for_sustained_quiet():
    q, clock = _make_queue()
    agent = _FakeAgent()
    q.enqueue(agent, "s1", {"task_cfg": {}})

    # A live turn: nothing dispatches.
    q.note_turn_started()
    assert q._pop_dispatchable() is None

    # Turn finished, but the settle window hasn't elapsed.
    q.note_turn_finished()
    assert q._pop_dispatchable() is None

    # Quiet long enough -> dispatchable.
    clock["t"] += _IDLE_SETTLE_S + 1
    item = q._pop_dispatchable()
    assert item is not None and item.session_key == "s1"
    assert q.pending_count() == 0


def test_dispatch_blocked_by_busy_server():
    q, clock = _make_queue(server_idle=False)
    agent = _FakeAgent()
    q.enqueue(agent, "s1", {"task_cfg": {}})
    q.note_turn_started()
    q.note_turn_finished()
    clock["t"] += _IDLE_SETTLE_S + 1
    # Process is quiet but the managed server has a processing slot
    # (another profile's session, a live prefill): hold.
    assert q._pop_dispatchable() is None
    assert q.pending_count() == 1


def test_aged_out_item_dispatches_despite_busy_server():
    q, clock = _make_queue(server_idle=False)
    agent = _FakeAgent()
    q.enqueue(agent, "s1", {"task_cfg": {"defer_max_age_s": 60}})
    q.note_turn_started()  # never goes quiet
    clock["t"] += 61
    item = q._pop_dispatchable()
    assert item is not None
    assert item.session_key == "s1"


def test_new_turn_resets_the_quiet_clock():
    q, clock = _make_queue()
    agent = _FakeAgent()
    q.enqueue(agent, "s1", {"task_cfg": {}})
    q.note_turn_started()
    q.note_turn_finished()
    clock["t"] += _IDLE_SETTLE_S - 2
    # A new prompt arrives just before the settle window closes.
    q.note_turn_started()
    clock["t"] += 30
    assert q._pop_dispatchable() is None  # still live
    q.note_turn_finished()
    assert q._pop_dispatchable() is None  # settle restarts
    clock["t"] += _IDLE_SETTLE_S + 1
    assert q._pop_dispatchable() is not None


def test_nested_turns_require_all_to_finish():
    q, clock = _make_queue()
    agent = _FakeAgent()
    q.enqueue(agent, "s1", {"task_cfg": {}})
    q.note_turn_started()
    q.note_turn_started()
    q.note_turn_finished()
    clock["t"] += _IDLE_SETTLE_S + 1
    assert q._pop_dispatchable() is None  # one turn still live
    q.note_turn_finished()
    clock["t"] += _IDLE_SETTLE_S + 1
    assert q._pop_dispatchable() is not None


# ── the decision wrapper ─────────────────────────────────────────


def _wrapper_agent(monkeypatch, defer="auto", managed=True):
    """A minimal object wearing the real _spawn_background_review."""
    import run_agent
    from agent import review_idle_queue as riq

    agent = _FakeAgent()
    agent._delegate_depth = 0
    calls = {"enqueued": [], "spawned": []}

    monkeypatch.setattr(
        "agent.background_review.load_background_review_settings",
        lambda: (True, {"defer": defer}),
    )
    monkeypatch.setattr(
        riq, "review_targets_managed_local", lambda a, cfg: managed
    )
    monkeypatch.setattr(
        riq.QUEUE, "enqueue",
        lambda a, key, kw: calls["enqueued"].append((key, kw)),
    )
    agent._spawn_background_review_now = (
        lambda **kw: calls["spawned"].append(kw)
    )
    bound = types.MethodType(run_agent.AIAgent._spawn_background_review, agent)
    return bound, calls


def test_wrapper_defers_managed_local_auto(monkeypatch):
    spawn, calls = _wrapper_agent(monkeypatch, defer="auto", managed=True)
    spawn([{"role": "user", "content": "hi"}], review_memory=True)
    assert len(calls["enqueued"]) == 1
    assert calls["spawned"] == []
    key, kwargs = calls["enqueued"][0]
    from hermes_constants import hermes_home_key
    import json
    assert json.loads(key) == [hermes_home_key(), "automatic", "sess-x"]
    assert kwargs["review_memory"] is True


def test_wrapper_spawns_immediately_for_non_managed(monkeypatch):
    spawn, calls = _wrapper_agent(monkeypatch, defer="auto", managed=False)
    spawn([{"role": "user", "content": "hi"}], review_skills=True)
    assert calls["enqueued"] == []
    assert len(calls["spawned"]) == 1


def test_wrapper_defer_never_is_old_behavior(monkeypatch):
    spawn, calls = _wrapper_agent(monkeypatch, defer="never", managed=True)
    spawn([{"role": "user", "content": "hi"}], review_memory=True)
    assert calls["enqueued"] == []
    assert len(calls["spawned"]) == 1


def test_wrapper_refine_bypasses_queue(monkeypatch):
    spawn, calls = _wrapper_agent(monkeypatch, defer="auto", managed=True)
    spawn([{"role": "user", "content": "hi"}], review_memory=True,
          focus="save the deploy workflow")
    assert calls["enqueued"] == []
    assert len(calls["spawned"]) == 1
    assert calls["spawned"][0]["focus"] == "save the deploy workflow"


def test_wrapper_bare_refine_bypasses_queue(monkeypatch):
    """/refine with no focus text is still explicit: never deferred."""
    spawn, calls = _wrapper_agent(monkeypatch, defer="auto", managed=True)
    spawn([{"role": "user", "content": "hi"}], review_memory=True,
          focus=None, explicit=True)
    assert calls["enqueued"] == []
    assert len(calls["spawned"]) == 1


def test_wrapper_cloud_fast_path_skips_runtime_resolution(monkeypatch):
    """No managed server on the machine -> the classifier answers from the
    TTL-cached netloc probe alone, without resolving the review runtime.
    Guards the cloud-only turn tail from growing new work."""
    from agent import review_idle_queue as riq

    resolved = {"count": 0}

    def _explode(agent, cfg):
        resolved["count"] += 1
        raise AssertionError("runtime resolution must not run")

    monkeypatch.setattr(
        "agent.auxiliary_managed_local._managed_local_netloc", lambda: "")
    monkeypatch.setattr(
        "agent.background_review._resolve_review_runtime", _explode)
    assert riq.review_targets_managed_local(object(), {}) is False
    assert resolved["count"] == 0


# ── requeue on preemption ────────────────────────────────────────


class _Run:
    def __init__(self, cancelled):
        self.cancel_requested = threading.Event()
        if cancelled:
            self.cancel_requested.set()


def _requeue_agent(monkeypatch, managed=True):
    import run_agent
    from agent import review_idle_queue as riq

    agent = _FakeAgent()
    calls = {"enqueued": []}
    monkeypatch.setattr(
        riq, "review_targets_managed_local", lambda a, cfg: managed
    )
    monkeypatch.setattr(
        riq.QUEUE, "enqueue",
        lambda a, key, kw: calls["enqueued"].append(kw),
    )
    agent._REVIEW_REQUEUE_MAX_ATTEMPTS = (
        run_agent.AIAgent._REVIEW_REQUEUE_MAX_ATTEMPTS
    )
    bound = types.MethodType(
        run_agent.AIAgent._maybe_requeue_preempted_review, agent
    )
    return bound, calls


def test_preempted_review_requeues(monkeypatch):
    requeue, calls = _requeue_agent(monkeypatch)
    requeue(_Run(cancelled=True),
            {"task_cfg": {"defer": "auto"}, "focus": None,
             "_requeue_attempts": 1})
    assert len(calls["enqueued"]) == 1
    # The attempt counter rides along so the cap survives the round trip.
    assert calls["enqueued"][0]["_requeue_attempts"] == 1


def test_completed_review_does_not_requeue(monkeypatch):
    requeue, calls = _requeue_agent(monkeypatch)
    requeue(_Run(cancelled=False),
            {"task_cfg": {"defer": "auto"}, "focus": None,
             "_requeue_attempts": 1})
    assert calls["enqueued"] == []


@pytest.mark.parametrize("loop_completed, requeued", [(True, False), (False, True)])
def test_cancel_after_the_review_loop_completed_does_not_replay_it(monkeypatch, loop_completed, requeued):
    """A live turn landing while a finished review tears down sets the cancel flag too late to
    stop anything: requeueing would replay (and re-consolidate) the snapshot it already examined.
    A cancel that interrupted the loop itself still requeues."""
    from agent import background_review as br

    requeue, calls = _requeue_agent(monkeypatch)
    run, parent = br._BackgroundReviewRun(), types.SimpleNamespace()

    class _Fork:
        _session_messages: list = []

        def run_conversation(self, **_):
            run.cancel()  # the next live turn arrives as the loop returns
            return {"completed": loop_completed, "interrupted": not loop_completed}

    monkeypatch.setattr(br, "build_cache_parity_fork", lambda *a, **k: (_Fork(), {}, False))
    monkeypatch.setattr(br, "_plugin_skips_skill_review", lambda *a, **k: False)
    monkeypatch.setattr(br, "_review_tool_whitelist", lambda *a, **k: ({"memory"}, set()))
    for name in ("_track_review_fork", "_record_review_usage_to_parent", "_release_fork_clients"):
        monkeypatch.setattr(br, name, lambda *a, **k: None)
    br._run_review_fork(parent, [{"role": "user", "content": "hi"}], "review", {}, run,
                        br._ReviewForkState(), review_memory=True)
    requeue(run, {"task_cfg": {"defer": "auto"}, "focus": None, "_requeue_attempts": 1})
    assert bool(calls["enqueued"]) is requeued


def test_requeue_attempt_cap(monkeypatch):
    requeue, calls = _requeue_agent(monkeypatch)
    requeue(_Run(cancelled=True),
            {"task_cfg": {"defer": "auto"}, "focus": None,
             "_requeue_attempts": 4})
    assert calls["enqueued"] == []


def test_requeue_skips_non_managed(monkeypatch):
    requeue, calls = _requeue_agent(monkeypatch, managed=False)
    requeue(_Run(cancelled=True),
            {"task_cfg": {"defer": "auto"}, "focus": None,
             "_requeue_attempts": 1})
    assert calls["enqueued"] == []


def test_dispatch_runs_under_the_enqueuing_profile_context(tmp_path, monkeypatch):
    """#108537: the enabled re-check and the spawn must run under the contextvars captured at
    enqueue (that profile's home + secret scope), not the shared dispatcher thread's ambient ones."""
    from agent import secret_scope as ss
    from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override

    ambient, on_home, off_home = (tmp_path / n for n in ("ambient", "on", "off"))
    for home, gate in ((ambient, False), (on_home, True), (off_home, False)):
        home.mkdir()
        (home / "config.yaml").write_text(
            f"auxiliary:\n  background_review:\n    enabled: {str(gate).lower()}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(ambient))
    q, clock = _make_queue()
    seen = []

    class _Agent:
        def _spawn_background_review_now(self, **kwargs):
            seen.append((kwargs["home"], get_hermes_home(), ss.get_secret("REVIEW_PROBE_KEY")))

    class _Stop(BaseException):
        pass

    class _DrainWake:
        def wait(self):
            if q.pending_count() == 0:
                raise _Stop
        def clear(self):
            pass

    agents = []  # Live sessions, not the queue, retain the review parent.
    ss.set_multiplex_active(True)
    try:
        for home in (on_home, off_home):
            tok = set_hermes_home_override(home)
            stok = ss.set_secret_scope({"REVIEW_PROBE_KEY": home.name}, profile_home=str(home))
            try:
                agent = _Agent()
                agents.append(agent)
                q.enqueue(agent, home.name, {"home": home, "task_cfg": {}})
            finally:
                ss.reset_secret_scope(stok)
                reset_hermes_home_override(tok)
        clock["t"] += defer_max_age_s(None) + 1  # aged out: dispatch regardless of idleness
        q._wake = _DrainWake()
        with pytest.raises(_Stop):
            q._run()  # the dispatcher itself runs with NO profile scope (ambient = disabled)
    finally:
        ss.set_multiplex_active(False)

    assert q.pending_count() == 0
    assert seen == [(on_home, on_home, "on")]


def test_automatic_reviews_keep_same_session_id_in_separate_profiles(monkeypatch, tmp_path):
    from run_agent import _review_queue_key
    from hermes_constants import set_hermes_home_override, reset_hermes_home_override

    queue, _clock = _make_queue()
    parents = [_FakeAgent(), _FakeAgent()]
    for index, parent in enumerate(parents):
        parent.session_id = "same-session-id"
        profile = tmp_path / f"profile-{index}"
        profile.mkdir()
        token = set_hermes_home_override(profile)
        try:
            queue.enqueue(parent, _review_queue_key(parent), {"messages_snapshot": [index]})
        finally:
            reset_hermes_home_override(token)
    assert queue.pending_count() == 2
    assert {item.kwargs["messages_snapshot"][0] for item in queue._pending.values()} == {0, 1}
