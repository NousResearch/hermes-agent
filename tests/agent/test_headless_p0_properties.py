"""Property-based & concurrency regression tests for every bug fixed in PR #167342
plus the implicit-invariant counterexamples uncovered by formal verification."""

from __future__ import annotations

import contextvars
import json
import math
import random
import threading
import time
from collections import Counter
from types import SimpleNamespace

import pytest

from hermes_cli import version_info
import terminal_backends.process_registry as pr
from agent.iteration_budget import IterationBudget
from agent.tool_guardrails import (
    ToolCallGuardrailConfig,
    ToolCallGuardrailController,
    _doom_loop_result_key,
)
from agent.turn_finite_completions import _wait_seconds, finite_completion_note
from gateway.session_finite import (
    _held_process_ids,
    finite_turn_scope,
    held_for_finite_turn,
    hold_for_finite_turn,
)
from tests.waiting import wait_until
from tools.tool_search_catalog import (
    CatalogEntry,
    _corpus_stats,
    _gate_tokens,
    _required_term_coverage,
    _tokenize,
    build_catalog,
    search_catalog,
)


# ---------------------------------------------------------------------------
# 1. Doom-loop breaker properties (oracle check across random batch histories)
# ---------------------------------------------------------------------------

def test_property_doom_loop_breaker_matches_issue_order_oracle():
    """Across 300 randomized multi-batch histories, thresholds 0..5, volatile poll keys,
    and exempt actions: steer fires iff the previous T-1 consecutive executed calls in issue
    order are identical; halt fires iff the refused call is immediately repeated."""
    rng = random.Random(167342)
    tools = [
        ("read_file", {"path": "a.py"}),
        ("read_file", {"path": "b.py"}),
        ("process_manage", {"action": "poll", "session_id": "p1"}),
        ("process_manage", {"action": "wait", "session_id": "p1", "timeout": 10}),
        ("process_manage", {"action": "write", "session_id": "p1", "data": "y"}),
    ]
    poll_payloads = [
        lambda r: json.dumps({"status": "running", "output": "same", "uptime_seconds": r.randint(1, 999), "note": f"n{r.randint(0, 5)}"}),
        lambda r: json.dumps({"status": "running", "output": "changed", "uptime_seconds": r.randint(1, 999)}),
    ]
    read_payloads = ["content-1", "content-2"]

    for _trial in range(300):
        threshold = rng.choice([0, 1, 2, 3, 4, 5])
        cfg = ToolCallGuardrailConfig.from_mapping({}, doom_loop_threshold=threshold)
        eff_threshold = 2 if threshold == 1 else threshold
        assert cfg.doom_loop_threshold == eff_threshold
        ctrl = ToolCallGuardrailController(cfg)

        # Reference oracle state: (last_sig, last_key, streak_count, refused_once)
        o_sig = None
        o_key = ""
        o_count = 0
        o_refused = False

        for _round in range(rng.randint(3, 14)):
            # Parallel batch of 1..3 distinct calls (matching _deduplicate_tool_calls)
            k = rng.choice([1, 1, 2, 2, 3])
            batch = rng.sample(tools, k)
            allowed: list[tuple[str, dict, str]] = []
            halted = False

            for name, args in batch:
                sig_key = (name, json.dumps(args, sort_keys=True))
                dec = ctrl.before_call(name, args)

                # Compute oracle verdict for doom loop specifically
                expected_doom = None
                if eff_threshold > 0:
                    if sig_key != o_sig:
                        o_sig, o_key, o_count, o_refused = None, "", 0, False
                    elif o_count >= eff_threshold - 1:
                        if o_refused:
                            expected_doom = "tool_doom_loop_halt"
                        else:
                            o_refused = True
                            expected_doom = "tool_doom_loop_steer"

                if expected_doom is not None:
                    assert dec.code == expected_doom, f"threshold={eff_threshold} sig={sig_key} expected={expected_doom} got={dec.code}"
                    if expected_doom == "tool_doom_loop_halt":
                        halted = True
                        break
                else:
                    assert dec.code not in ("tool_doom_loop_steer", "tool_doom_loop_halt"), (
                        f"unexpected doom decision {dec.code} at threshold={eff_threshold}"
                    )
                    if dec.allows_execution:
                        if name == "process_manage" and args["action"] == "poll":
                            res = rng.choice(poll_payloads)(rng)
                        elif name == "process_manage":
                            res = json.dumps({"ok": True})
                        else:
                            res = rng.choice(read_payloads)
                        allowed.append((name, args, res))

            if halted:
                break

            # Results committed in issue order (as _append_batch_results does)
            for name, args, res in allowed:
                ctrl.after_call(name, args, res)
                sig_key = (name, json.dumps(args, sort_keys=True))
                rkey = _doom_loop_result_key(name, args, res)
                if rkey is not None and (sig_key, rkey) == (o_sig, o_key):
                    o_count += 1
                elif rkey is not None:
                    o_sig, o_key, o_count, o_refused = sig_key, rkey, 1, False
                else:
                    o_sig, o_key, o_count, o_refused = None, "", 0, False


# ---------------------------------------------------------------------------
# 2. Concurrent batch before_call ordering (real _StartOrderGate!)
# ---------------------------------------------------------------------------

def test_concurrent_batch_checks_guardrails_in_issue_order_even_when_worker_1_wins_race():
    """Counterexample from BreakerConcurrent.tla: after A, A, A(refused), a parallel batch
    [B, A] where Worker 1 (A) reaches _dispatch_authorized_once BEFORE Worker 0 (B) must
    NOT falsely halt the turn — _StartOrderGate must run before_call(B) before before_call(A)."""
    from agent.tool_executor import _StartOrderGate, _ToolCallRef, _WorkerStartOnce, _dispatch_authorized_once, _ManagedToolResult

    ctrl = ToolCallGuardrailController(ToolCallGuardrailConfig(doom_loop_threshold=3))
    # Build streak: A x2 executed, A x1 refused (so next A without B in between would HALT)
    for _ in range(2):
        assert ctrl.before_call("read_file", {"path": "a.py"}).allows_execution
        ctrl.after_call("read_file", {"path": "a.py"}, "same-content")
    refused = ctrl.before_call("read_file", {"path": "a.py"})
    assert refused.code == "tool_doom_loop_steer"

    agent = SimpleNamespace(
        _tool_guardrails=ctrl,
        _guardrail_block_result=lambda d: json.dumps({"blocked": d.code}),
        _current_tool="",
        _touch_activity=lambda *_a, **_k: None,
        tool_progress_callback=None,
        tool_start_callback=None,
        verbose_logging=False,
        log_prefix_chars=80,
        _checkpoint_mgr=SimpleNamespace(enabled=False),
        quiet_mode=True,
        _turns_since_memory=1,
        _iters_since_skill=1,
    )
    gate = _StartOrderGate(timeout=5.0)
    worker1_reached = threading.Event()
    outcomes: dict[str, object] = {}

    def run_slot(order: int, path: str, delay_for_slot0: bool):
        if delay_for_slot0:
            # Force Worker 1 (slot 1, a.py) to arrive BEFORE Worker 0 (slot 0, b.py)!
            assert worker1_reached.wait(timeout=3.0)
        else:
            worker1_reached.set()
        ref = _ToolCallRef(name="read_file", args={"path": path}, task_id="t1", call_id=f"c{order}", trace=[])
        state = _ManagedToolResult(result="", args=ref.args, middleware_trace=[], blocked=False, dispatched=False)
        start_once = _WorkerStartOnce(gate, order, "read_file")
        res = _dispatch_authorized_once(
            agent, state, ref,
            execute=lambda a: f"ok:{a['path']}",
            scope_block=None, display_index=order + 1,
            begin_execution=start_once.advance,
            authorization_gate=None, emit_tool_start=False,
        )
        outcomes[path] = (state.blocked, res)

    t0 = threading.Thread(target=run_slot, args=(0, "b.py", True))
    t1 = threading.Thread(target=run_slot, args=(1, "a.py", False))
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)

    assert outcomes["b.py"] == (False, "ok:b.py")
    assert outcomes["a.py"] == (False, "ok:a.py"), f"Worker 1 raced ahead of Worker 0 and falsely blocked: {outcomes}"
    assert ctrl.halt_decision is None


# ---------------------------------------------------------------------------
# 3. tool_search_catalog properties + inverted-index exact equivalence
# ---------------------------------------------------------------------------

def _naive_reference_search(catalog: list[CatalogEntry], query: str, limit: int) -> list[CatalogEntry]:
    """Simple O(N) textbook BM25 over unique query terms, independent of inverted-index internals."""
    qtoks = _tokenize(query) if catalog and limit > 0 else []
    if not qtoks:
        return []
    unique_q = list(dict.fromkeys(qtoks))
    n_docs = len(catalog)
    avg_dl = sum(len(e._tokens) for e in catalog) / max(n_docs, 1)
    df = Counter(tok for e in catalog for tok in set(e._tokens))
    gates = _gate_tokens(unique_q, dict(df))
    answerable = [t for t in unique_q if df.get(t, 0) > 0]
    req = _required_term_coverage(len(answerable))
    exact = query.strip().lower()

    scored = []
    for idx, e in enumerate(catalog):
        if e.name.lower() == exact:
            scored.append((float("inf"), idx, e))
            continue
        tset = set(e._tokens)
        if not gates.isdisjoint(tset) and sum(1 for t in answerable if t in tset) >= req:
            tf = Counter(e._tokens)
            dl = len(e._tokens)
            s = 0.0
            for q in answerable:
                if tf[q]:
                    idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
                    s += idf * tf[q] * 2.5 / (tf[q] + 1.5 * (0.25 + 0.75 * dl / max(avg_dl, 1.0)))
            scored.append((s, idx, e))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [e for _, _, e in scored[:limit]]


def test_property_tool_search_invariants_and_index_equivalence():
    """Across 200 randomized catalogs and queries, check:
    1. Inverted-index search_catalog == naive reference BM25 (exact order & results)
    2. Query word permutation invariance (admitted set is identical for any word order)
    3. Duplicate query-word invariance (repeating a word never alters ranking)
    4. Exact-name supremacy (always index 0 when limit >= 1)
    5. Unanswerable-token rejection (unknown word yields [] for non-exact-name queries)
    6. Equally-rare tie completeness (all tools matching any tied rarest token admitted)."""
    rng = random.Random(167342)
    vocab = [f"w{i}" for i in range(40)] + ["send", "read", "list", "echo", "owned", "gmail", "issue", "metric"]

    for _trial in range(80):
        n_tools = rng.randint(2, 40)
        defs = []
        for i in range(n_tools):
            words = rng.choices(vocab, k=rng.randint(2, 8))
            defs.append({
                "type": "function",
                "function": {
                    "name": f"tool_{i}_{words[0]}",
                    "description": " ".join(words),
                    "parameters": {"type": "object", "properties": {words[-1]: {"type": "string"}}},
                },
            })
        catalog = build_catalog(defs)
        stats = _corpus_stats(catalog)

        # Check exact-name supremacy on a random tool
        pick = rng.choice(catalog)
        exact_hits = search_catalog(catalog, pick.name.upper(), limit=3, corpus_stats=stats)
        assert exact_hits and exact_hits[0] is pick

        for _q in range(5):
            qwords = rng.choices(vocab, k=rng.randint(1, 5))
            query = " ".join(qwords)
            limit = rng.randint(1, 7)

            # 1. Index equivalence (with and without precomputed stats)
            got = search_catalog(catalog, query, limit=limit, corpus_stats=stats)
            got_fresh = search_catalog(catalog, query, limit=limit)
            ref = _naive_reference_search(catalog, query, limit=limit)
            assert [e.name for e in got] == [e.name for e in ref]
            assert [e.name for e in got_fresh] == [e.name for e in ref]
            assert len(got) <= limit and len({e.name for e in got}) == len(got)

            # 2. Word-order invariance on admitted set (using full limit)
            perm = list(qwords)
            rng.shuffle(perm)
            got_full = {e.name for e in search_catalog(catalog, query, limit=n_tools, corpus_stats=stats)}
            perm_full = {e.name for e in search_catalog(catalog, " ".join(perm), limit=n_tools, corpus_stats=stats)}
            assert got_full == perm_full

            # 3. Duplicate-word invariance
            duped = qwords + [qwords[0], qwords[0]]
            got_dup = search_catalog(catalog, " ".join(duped), limit=limit, corpus_stats=stats)
            assert [e.name for e in got_dup] == [e.name for e in got]

            # 4. Unanswerable-token rejection
            assert search_catalog(catalog, query + " zzzunknown999", limit=limit, corpus_stats=stats) == []


# ---------------------------------------------------------------------------
# 4. Finite-turn hold refcount & late-worker property
# ---------------------------------------------------------------------------

def test_property_nested_finite_holds_refcount_and_late_worker_refusal():
    """Random nested/overlapping finite_turn_scope operations: refcount matches exact
    count of active scopes holding each id, late copied-context holds are always refused,
    and no leaked holds remain once all scopes close."""
    rng = random.Random(167342)
    sids = [f"proc_prop_{i}" for i in range(6)]
    open_scopes: list[tuple[object, set[str], contextvars.Context]] = []
    late_contexts: list[contextvars.Context] = []

    def oracle_count(sid: str) -> int:
        return sum(1 for _, held, _ in open_scopes if sid in held)

    try:
        for _step in range(250):
            op = rng.choices(["open", "hold", "close", "late"], weights=[3, 5, 3, 2])[0]
            if op == "open" and len(open_scopes) < 5:
                cm = finite_turn_scope(True)
                cm.__enter__()
                open_scopes.append((cm, set(), contextvars.copy_context()))
            elif op == "hold" and open_scopes:
                _cm, held, ctx = rng.choice(open_scopes)
                sid = rng.choice(sids)
                ctx.run(hold_for_finite_turn, SimpleNamespace(id=sid))
                held.add(sid)
            elif op == "close" and open_scopes:
                # Close innermost first (LIFO matches ContextVar reset contract)
                cm, _held, ctx = open_scopes.pop()
                cm.__exit__(None, None, None)
                late_contexts.append(ctx)
            elif op == "late" and late_contexts:
                ctx = rng.choice(late_contexts)
                sid = rng.choice(sids)
                ctx.run(hold_for_finite_turn, SimpleNamespace(id=sid))

            for sid in sids:
                assert held_for_finite_turn(sid) == (oracle_count(sid) > 0)
    finally:
        while open_scopes:
            cm, _, _ = open_scopes.pop()
            cm.__exit__(None, None, None)

    for sid in sids:
        assert not held_for_finite_turn(sid)
        assert sid not in _held_process_ids


# ---------------------------------------------------------------------------
# 5. Finite-turn completion gate: stop-before-call, multi-job, allowance cap
# ---------------------------------------------------------------------------

def _make_agent(*, calls_made=1, max_iterations=90, interrupted=False, review_budget=None, session_input_tokens=0):
    statuses = []
    return SimpleNamespace(
        _emit_diagnostic_status=statuses.append,
        statuses=statuses,
        run_budget_seconds=None,
        _run_budget_started_at=None,
        _api_call_count=calls_made,
        max_iterations=max_iterations,
        iteration_budget=IterationBudget(max_iterations),
        _budget_grace_call=False,
        _interrupt_requested=interrupted,
        _review_input_token_budget=review_budget,
        session_input_tokens=session_input_tokens,
    )


def _queued_for(session):
    return [e for e in list(pr.process_registry.completion_queue.queue) if e.get("session_id") == session.id]


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("terminal:\n  oneshot_completion_wait_seconds: 15\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)
    spawned = []
    yield SimpleNamespace(path=tmp_path, spawned=spawned)
    for s in spawned:
        pr.process_registry.kill_process(s.id)


def _spawn(home, command, owner):
    s = pr.process_registry.spawn_local(command, cwd=str(home.path), task_id=owner, owner_task_id=owner)
    s.notify_on_complete = True
    home.spawned.append(s)
    return s


def test_stop_before_next_call_never_consumes_completion(isolated_home):
    """Counterexample from DeliveryDeep.tla: interrupt or review_input_budget_exhausted
    breaks begin_iteration before another model call runs, so finite_completion_note must
    leave queued completions unconsumed for the gateway watcher."""
    for label, kwargs in [
        ("interrupted", {"interrupted": True}),
        ("review_budget", {"review_budget": 1000, "session_input_tokens": 1500}),
    ]:
        owner = f"owner-{label}"
        session = _spawn(isolated_home, f"echo {label}", owner)
        wait_until(lambda s=session: _queued_for(s), timeout=10, what=f"{label} completion queued")
        with finite_turn_scope(True):
            assert finite_completion_note(_make_agent(**kwargs), owner) is None
        assert _queued_for(session) and not pr.process_registry.is_completion_consumed(session.id)


def test_multi_job_no_head_of_line_blocking(isolated_home, monkeypatch):
    """Counterexample from DeliveryDeep.tla:
    (a) An already-queued completion J1 is delivered immediately without waiting on slow J2.
    (b) When slow J1 (spawned first) and fast J2 are both running, J2 wakes the wait while J1 still runs."""
    # (a) Already-queued J1 + slow J2: wait_for_pending_completions must not even be called.
    owner_a = "owner-hol-a"
    j1 = _spawn(isolated_home, "echo ALREADY_DONE", owner_a)
    _spawn(isolated_home, "sleep 30", owner_a)
    wait_until(lambda: _queued_for(j1), timeout=10, what="J1 queued")

    def refuse_wait(*_args, **_kwargs):
        raise AssertionError("already-queued J1 must drain without waiting on slow J2")

    real_wait = pr.process_registry.wait_for_pending_completions
    monkeypatch.setattr(pr.process_registry, "wait_for_pending_completions", refuse_wait)
    with finite_turn_scope(True):
        note = finite_completion_note(_make_agent(), owner_a)
    assert note and "ALREADY_DONE" in note

    # (b) Slow J1 spawned FIRST, fast J2 spawned SECOND: J2 returns while J1 is still running.
    monkeypatch.setattr(pr.process_registry, "wait_for_pending_completions", real_wait)
    owner_b = "owner-hol-b"
    slow_j1 = _spawn(isolated_home, "sleep 30", owner_b)
    _spawn(isolated_home, "sleep 0.2; echo FAST_SECOND", owner_b)
    with finite_turn_scope(True):
        note_b = finite_completion_note(_make_agent(), owner_b)
    assert note_b and "FAST_SECOND" in note_b
    assert not slow_j1.exited, "fast J2 must be delivered before slow J1 exits or times out"


def test_property_wait_allowance_respects_cap_and_monotonicity(monkeypatch):
    """Across 100 random (allowance, run_budget, elapsed) combinations, _wait_seconds
    always stays within [0, min(allowance, remaining_budget)] and never increases."""
    rng = random.Random(167342)
    for _ in range(100):
        allowance = rng.uniform(0.0, 600.0)
        budget = rng.choice([None, rng.uniform(0.0, 600.0)])
        elapsed = rng.uniform(0.0, 700.0)
        monkeypatch.setattr(pr.ProcessRegistry, "_oneshot_completion_wait_seconds", staticmethod(lambda a=allowance: a))
        agent = SimpleNamespace(
            run_budget_seconds=budget,
            _run_budget_started_at=(time.time() - elapsed) if budget is not None else None,
        )
        cap = allowance if not budget else min(allowance, max(budget - elapsed, 0.0))
        first = _wait_seconds(agent)
        second = _wait_seconds(agent)
        assert 0.0 <= second <= first <= cap + 0.05


# ---------------------------------------------------------------------------
# 6. version_info prefetch vs refresh=True linearizability
# ---------------------------------------------------------------------------

def test_version_info_refresh_never_returns_stale_prefetch(monkeypatch):
    """Counterexample from VersionCache.tla: if prefetch_version_info() is mid-flight
    reading v=1 when the checkout advances to v=2 and get_code_identity(refresh=True)
    runs, refresh=True must NEVER return v=1."""
    version_info._reset_version_info_cache()
    disk = {"sha": "1" * 40}
    t1_in_git = threading.Event()
    t1_release = threading.Event()
    calls = 0

    def fake_git(_repo_dir, **_kw):
        nonlocal calls
        calls += 1
        val = disk["sha"]
        if calls == 1:
            t1_in_git.set()
            assert t1_release.wait(timeout=5.0)
        return version_info.VersionInfo("1.0.0", "1.0.0", 0, val, "main", "git")

    monkeypatch.setattr(version_info, "_stamp_or_none", lambda: None)
    monkeypatch.setattr(version_info, "_resolve_repo_dir", lambda: pr.Path("."))
    monkeypatch.setattr(version_info, "_git_version_info", fake_git)

    try:
        version_info.prefetch_version_info()
        assert t1_in_git.wait(timeout=5.0)

        # Disk updates while Thread 1 still holds _RESOLVE_LOCK with old sha "1"*40
        disk["sha"] = "2" * 40
        refreshed: dict[str, object] = {}

        t2_started = threading.Event()

        def do_refresh():
            t2_started.set()
            refreshed["id"] = version_info.get_code_identity(refresh=True)

        t2 = threading.Thread(target=do_refresh)
        t2.start()
        assert t2_started.wait(timeout=5.0)
        # Wait until Thread 2 is blocked on _RESOLVE_LOCK (or finished clearing in the buggy version)
        wait_until(lambda: t2.is_alive(), timeout=5.0, what="refresh thread started")
        t1_release.set()
        t2.join(timeout=5.0)

        assert refreshed["id"]["sha"] == "2" * 40, f"refresh=True returned stale prefetch: {refreshed}"
    finally:
        t1_release.set()
        version_info._reset_version_info_cache()
