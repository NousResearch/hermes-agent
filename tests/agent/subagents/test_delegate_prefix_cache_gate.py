"""Prompt-cache warm-up gate for batch subagents (delegation.prefix_stagger_seconds)."""

import threading
import time
from types import SimpleNamespace

import pytest

from hermes_constants import get_hermes_home
from tests.waiting import wait_until
from agent.subagents import batch as delegate_tool_dispatch
from agent.subagents.child_run import _attach_child
from agent.subagents.prefix_gate import PrefixCacheGate


def _child(**kw):
    base = dict(provider="anthropic", base_url="https://api.anthropic.com", model="claude", api_mode="anthropic_messages",
                _use_prompt_caching=True, session_api_calls=0, _last_activity_desc=None, _interrupt_requested=False)
    return SimpleNamespace(**{**base, **kw})


def test_cache_sharing_siblings_start_only_after_the_leaders_first_response_begins():
    leader, sibling = _child(), _child()
    other_route, uncached = _child(model="other"), _child(_use_prompt_caching=False)
    children = [(i, {}, c) for i, c in enumerate((leader, sibling, other_route, uncached))]
    gate = PrefixCacheGate.for_children(children, max_wait_s=30)
    assert gate is not None
    started, first_chunk, release = set(), threading.Event(), threading.Event()

    def leader_run():
        started.add("leader")
        first_chunk.wait(5)
        leader._last_activity_desc = "receiving stream response"  # first chunk of the leader's first response
        release.wait(5)

    threads = [threading.Thread(target=gate.run, args=(leader, leader_run))]
    threads += [threading.Thread(target=gate.run, args=(c, lambda n=n: started.add(n)))
                for c, n in ((sibling, "sibling"), (other_route, "other_route"), (uncached, "uncached"))]
    for t in threads:
        t.start()
    wait_until(lambda: {"leader", "other_route", "uncached"} <= started, timeout=5)  # nothing to share: no wait
    assert "sibling" not in started  # held while the leader's request is still in flight
    first_chunk.set()
    wait_until(lambda: "sibling" in started, timeout=5)  # released by the first chunk, long before the 30 s cap
    for t in threads[1:]:
        t.join(5)
    assert threads[0].is_alive()  # the leader is still streaming; the siblings did not wait for it to finish
    release.set()
    threads[0].join(5)


def test_gate_is_off_by_default_bounded_by_the_cap_and_a_stopped_sibling_never_starts():
    leader, sibling, stopped = _child(), _child(), _child(_interrupt_requested=True)
    children = [(0, {}, leader), (1, {}, sibling), (2, {}, stopped)]
    assert PrefixCacheGate.for_children(children, max_wait_s=0) is None
    assert PrefixCacheGate.for_children([(0, {}, _child(_use_prompt_caching=False)), (1, {}, sibling)], 30) is None

    gate = PrefixCacheGate.for_children(children, max_wait_s=0.2)
    assert gate is not None
    t0 = time.monotonic()
    assert gate.run(sibling, lambda: "ran") == "ran"  # the leader never answered: the cap releases the sibling
    assert 0.15 <= time.monotonic() - t0 < 2
    assert gate.run(stopped, lambda: "ran") is None


def _gated_batch(parent, kids, run_child):
    tasks = [{"goal": f"g{i}"} for i in range(len(kids))]
    return SimpleNamespace(parent_agent=parent, task_list=tasks, children=[(i, tasks[i], c) for i, c in enumerate(kids)],
                           live_deleg_id=None, max_children=len(kids), unit_id=None, live_paths=[], run_child=run_child,
                           waves=None)


def test_background_siblings_ignore_a_parent_stop_and_a_sibling_stopped_while_waiting_is_released():
    (get_hermes_home() / "config.yaml").write_text("delegation:\n  prefix_stagger_seconds: 30\n", encoding="utf-8")
    parent = SimpleNamespace(_interrupt_requested=False, _delegate_spinner=None, _delegate_depth=0,
                             _active_children=[], _active_children_lock=threading.Lock())
    closed, ran = [], []
    kids = [_child(name=f"c{i}", _delegate_role="leaf", close=lambda n=f"c{i}": closed.append(n)) for i in range(3)]
    for c in kids:
        _attach_child(parent, c)

    def run_child(i, task, c):
        ran.append(i)
        if i == 0:
            wait_until(lambda: closed, timeout=5)  # c2 was stopped and released while the gate still held it
            c.session_api_calls = 1  # the leader's first response landed: the gate opens
        return {"task_index": i, "status": "completed", "summary": "x", "api_calls": 1, "duration_seconds": 0}

    def stop_soon():
        wait_until(lambda: 0 in ran, timeout=5)  # the leader's request is in flight; the siblings are gated
        parent._interrupt_requested = True  # the user stops the parent's foreground turn
        kids[2]._interrupt_requested = True  # and this one sibling individually

    threading.Thread(target=stop_soon).start()
    results = []
    delegate_tool_dispatch._run_children_parallel(_gated_batch(parent, kids, run_child), results,
                                                  honor_parent_interrupt=False)
    assert [r["status"] for r in results] == ["completed", "completed", "interrupted"]
    assert sorted(ran) == [0, 1]  # a detached unit outlives the parent's turn; only the stopped sibling is skipped
    assert closed == ["c2"] and [c.name for c in parent._active_children] == ["c0", "c1"]  # c0/c1 own their cleanup


def test_a_non_streamed_first_response_or_a_failed_leader_releases_siblings_before_the_cap():
    leader, sibling = _child(), _child()
    gate = PrefixCacheGate([leader], max_wait_s=30)
    sibling_ran = threading.Event()

    def leader_run():
        leader.session_api_calls = 1  # a non-streamed first response landed; the leader keeps working
        sibling_ran.wait(20)

    threading.Thread(target=gate.run, args=(leader, leader_run)).start()
    t0 = time.monotonic()
    assert gate.run(sibling, lambda: sibling_ran.set() or "ran") == "ran"
    assert time.monotonic() - t0 < 10  # released by the API-call count, not by the leader exiting

    leader, sibling = _child(), _child()
    gate = PrefixCacheGate([leader], max_wait_s=30)

    def leader_fails():
        raise RuntimeError("provider 500 before any chunk")

    with pytest.raises(RuntimeError):
        gate.run(leader, leader_fails)
    t0 = time.monotonic()
    assert gate.run(sibling, lambda: "ran") == "ran"
    assert time.monotonic() - t0 < 10  # nothing will ever be cached: the leader's exit opens the gate


def test_queued_children_cancelled_by_a_parent_stop_are_detached_and_closed():
    # Default config (no gate): this teardown runs with the option off.
    parent = SimpleNamespace(_interrupt_requested=False, _delegate_spinner=None, _delegate_depth=0,
                             _active_children=[], _active_children_lock=threading.Lock())
    closed = []
    kids = [_child(name=f"c{i}", _delegate_role="leaf", close=lambda n=f"c{i}": closed.append(n)) for i in range(3)]
    for c in kids:
        _attach_child(parent, c)
    started, unblock = threading.Event(), threading.Event()

    def run_child(i, task, c):
        started.set()
        unblock.wait(5)  # holds the only worker, so c1 and c2 stay queued
        return {"task_index": i, "status": "completed", "summary": "x", "api_calls": 1, "duration_seconds": 0}

    def stop_soon():
        started.wait(5)
        parent._interrupt_requested = True

    batch = _gated_batch(parent, kids, run_child)
    batch.max_children = 1
    threading.Thread(target=stop_soon).start()
    results = []
    delegate_tool_dispatch._run_children_parallel(batch, results, honor_parent_interrupt=True)
    unblock.set()
    assert [r["status"] for r in results] == ["interrupted"] * 3
    assert sorted(closed) == ["c1", "c2"] and [c.name for c in parent._active_children] == ["c0"]


def test_each_cache_sharing_cohort_waits_only_for_its_own_leader():
    # Task 0 is uncached, tasks 1-3 share one route, 4-5 share another; tasks 6-7 are route A under another profile.
    uncached, a1, a2, a3 = _child(_use_prompt_caching=False), _child(), _child(), _child()
    b1, b2 = _child(model="b"), _child(model="b")
    work = dict(_delegate_profile_home="/profiles/work")
    a_other_profile, p2 = _child(**work), _child(**work)
    kids = [uncached, a1, a2, a3, b1, b2, a_other_profile, p2]
    children = [(i, {}, c) for i, c in enumerate(kids)]
    assert PrefixCacheGate.for_children(children, 30) is not None  # main: an uncached task 0 left it all ungated
    frozen = iter(int, 1)  # an injected clock that never advances: only a leader's first chunk can open a gate
    gate = PrefixCacheGate.for_children(children, 30, clock=lambda: next(frozen))
    started, release, p_exit = set(), threading.Event(), threading.Event()

    def leader(c, name):
        def body():
            started.add(name)
            (p_exit if c is a_other_profile else release).wait(5)
        return body

    threads = [threading.Thread(target=gate.run, args=(c, leader(c, n)), daemon=True)
               for c, n in ((a1, "a1"), (b1, "b1"), (a_other_profile, "a_other_profile"))]
    threads += [threading.Thread(target=gate.run, args=(c, lambda n=n: started.add(n)), daemon=True)
                for c, n in ((uncached, "uncached"), (a2, "a2"), (a3, "a3"), (b2, "b2"), (p2, "p2"))]
    for t in threads:
        t.start()
    wait_until(lambda: {"a1", "b1", "a_other_profile", "uncached"} <= started, timeout=5)  # leaders never wait
    b1._last_activity_desc = "receiving stream response"  # only cohort B's leader starts streaming
    wait_until(lambda: "b2" in started, timeout=5)
    p_exit.set()  # the other profile's leader exits (e.g. failed before any chunk): only its own gate opens
    wait_until(lambda: "p2" in started, timeout=5)
    assert not {"a2", "a3"} & started  # cohort A still waits on ITS leader, not on B's or the profile's
    a1.session_api_calls = 1
    wait_until(lambda: {"a2", "a3"} <= started, timeout=5)
    release.set()
    for t in threads:
        t.join(5)


_TOOLS = [{"type": "function", "function": {"name": "read_file"}}, {"type": "function", "function": {"name": "terminal"}}]


@pytest.mark.parametrize("field, value", [
    ("api_key", "sk-other-account"), ("ephemeral_system_prompt", "You are a reviewer."),
    ("tools", _TOOLS[:1]), ("base_url", "https://proxy.example/v1"), ("api_mode", "chat_completions"),
    ("_delegate_profile_home", "/profiles/work"),
])
def test_a_child_differing_in_one_cache_identity_field_leads_its_own_cohort(field, value):
    shared = dict(api_key="sk-main", ephemeral_system_prompt="You are a worker.", tools=_TOOLS)
    a1, a2 = _child(**shared), _child(**shared)
    v1, v2 = _child(**{**shared, field: value}), _child(**{**shared, field: value})
    gate = PrefixCacheGate.for_children([(i, {}, c) for i, c in enumerate((a1, a2, v1, v2))], 30)
    assert gate.leader_of(a2) is a1 and gate.leader_of(v2) is v1
    assert gate.leader_of(v1) is None  # leads its own cohort: never waits on a1's cache entry


def _cohorts(*kids):
    return PrefixCacheGate.for_children([(i, {}, c) for i, c in enumerate(kids)], 30)


def test_minimax_and_key_cmd_token_sources_built_per_child_share_a_cohort_without_minting(monkeypatch):
    from agent.command_token_source import CommandTokenSource
    from agent.credential_source import MINIMAX_OAUTH, tag_credential_source
    from hermes_cli import auth_minimax

    def mint():
        raise AssertionError("grouping must never mint a token")

    monkeypatch.setattr(auth_minimax, "_minimax_fresh_state", mint)
    # delegation.provider: minimax-oauth gives each child its own token provider (agent_init wraps the string token).
    m1, m2 = (_child(api_key=auth_minimax.build_minimax_oauth_token_provider()) for _ in range(2))
    assert m1.api_key is not m2.api_key
    assert _cohorts(m1, m2).leader_of(m2) is m1
    k1, k2 = (_child(api_key=CommandTokenSource("printf sk-kc")) for _ in range(2))
    assert _cohorts(k1, k2).leader_of(k2) is k1
    # A source tag alone names a kind of credential, not an account: two such callables never wait on each other.
    t1, t2 = (_child(api_key=tag_credential_source(lambda: "tok", MINIMAX_OAUTH)) for _ in range(2))
    assert _cohorts(t1, t2) is None
    assert _cohorts(_child(api_key=CommandTokenSource("printf a")), _child(api_key=CommandTokenSource("printf b"))) is None


def test_an_unknown_callable_key_shares_a_cohort_only_with_children_holding_the_same_object():
    inherited = lambda: "tok"  # children that inherit the parent's callable all hold this one object
    c1, c2 = _child(api_key=inherited), _child(api_key=inherited)
    assert _cohorts(c1, c2).leader_of(c2) is c1
    assert _cohorts(_child(api_key=lambda: "tok"), _child(api_key=lambda: "tok")) is None


def test_a_child_leasing_from_a_multi_entry_pool_neither_leads_nor_waits():
    from agent.credential_pool.entries import PooledCredential
    from agent.credential_pool.pool import CredentialPool

    def pool(*keys):
        return CredentialPool("custom", [PooledCredential(provider="custom", id=k, label=k, auth_type="api_key",
                                                          priority=p, source="manual", access_token=f"sk-{k}")
                                         for p, k in enumerate(keys)])

    shared = pool("A", "B")  # every child starts on A; the lease at run time may bind B
    p1, p2, p3 = (_child(api_key="sk-A", _credential_pool=shared) for _ in range(3))
    assert _cohorts(p1, p2, p3) is None
    s1, s2 = _child(api_key="sk-A"), _child(api_key="sk-A")
    gate = _cohorts(p1, s1, p2, s2)
    assert gate.leader_of(s2) is s1 and gate.leader_of(p1) is None and gate.leader_of(p2) is None
    started = []
    gate.run(p2, lambda: started.append("p2"))  # s1, the cohort's leader, never answered: p2 still runs at once
    assert started == ["p2"]
    single = pool("A")  # one entry: the lease can only bind it
    o1, o2 = (_child(api_key="sk-A", _credential_pool=single) for _ in range(2))
    assert _cohorts(o1, o2).leader_of(o2) is o1
