"""RUN-063: a resent delegate_task call (same caller tool_call_id) never spawns a second run.

The reply to an admitted spawn is lost; the caller resends the identical call, also after the run completed and
after a restart (a fresh module state; the record is on disk). It gets the original receipt and no new execution.
A concurrent resend waits for the original's receipt. A NEW call with the identical goal runs. The same id with
other arguments is refused. The owner is the compression chain: a resend after compression rotation replays, while
a fresh identical call whose generated id collides with a compressed-away request is renamed at emission and runs.
Drives the real ``delegate_task`` spawn path with only child construction and the async registry hand-off replaced.
"""

import importlib
import json
import os
import threading
from unittest.mock import MagicMock

import pytest

import agent.subagents.spawn as dt
from agent.subagents import dispatch_receipts
from tests.tools.test_delegate import _make_mock_parent


@pytest.fixture
def spawns(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(dt, "_build_child_agent", lambda **kw: MagicMock())
    monkeypatch.setattr("agent.subagents.routes._resolve_delegation_credentials", lambda *a, **kw: {
        "model": "test-model", "provider": "custom", "base_url": None, "api_key": None,
        "api_mode": None, "command": None, "args": None,
    })
    monkeypatch.setattr("agent.subagents.batch._resolve_async_wake_sid", lambda *a, **kw: "")
    monkeypatch.setattr("tools.delegate_task_tool.session_joins_delegation", lambda _p: False)
    state: dict = {"units": [], "gate": None}

    def hand_off(call, fields, registration, unit):
        if state["gate"] is not None:
            state["gate"].wait(5)  # admission still in flight
        state["units"].append(unit.unit_id)
        return {"status": "dispatched", "delegation_id": unit.unit_id}

    monkeypatch.setattr("agent.subagents.batch._hand_off", hand_off)
    return state


class _Lineage:
    """Compression chains by session id (the store's ``get_compression_lineage`` read)."""

    def __init__(self, *chains):
        self.chains = {sid: list(chain) for chain in chains for sid in chain}

    def get_compression_lineage(self, sid):
        return self.chains.get(sid, [sid])


def _parent(session_id="parent-sess", db=None):
    parent = _make_mock_parent()
    parent.session_id = session_id
    parent.persistence = None
    parent._session_db = db
    return parent


def _delegate(parent, request_id, goal="file the report"):
    return json.loads(dt.delegate_task(goal=goal, parent_agent=parent, background=True, request_id=request_id))


def test_lost_reply_resend_returns_original_receipt_and_never_respawns(spawns):
    parent = _parent()
    first = _delegate(parent, "call_A")
    assert first["status"] == "dispatched" and len(spawns["units"]) == 1
    # Reply lost; the run completes; the identical call is resent, also after a restart (fresh module state).
    again = _delegate(parent, "call_A")
    importlib.reload(dispatch_receipts)
    after_restart = _delegate(parent, "call_A")
    for replay in (again, after_restart):
        assert replay["replayed"] is True and replay["delegation_id"] == first["delegation_id"]
    assert spawns["units"] == [first["delegation_id"]]  # one execution, the original one
    # A new call with the identical goal is an intentional repeat: it runs (never deduplicated by goal).
    repeat = _delegate(parent, "call_B")
    assert repeat["status"] == "dispatched" and "replayed" not in repeat
    assert repeat["delegation_id"] != first["delegation_id"] and len(spawns["units"]) == 2
    # Same id, other arguments: refused, nothing disclosed.
    refused = _delegate(parent, "call_A", goal="something else")
    assert "Not dispatched" in refused["error"] and first["delegation_id"] not in json.dumps(refused)
    assert len(spawns["units"]) == 2
    # Another owner (a fork, a subagent, another conversation) reusing a colliding id is its own request.
    assert _delegate(_parent("x-sess"), "call_A")["status"] == "dispatched"
    # No caller id (internal callers such as /review): no identity, every call runs.
    assert _delegate(parent, None)["status"] == "dispatched" and len(spawns["units"]) == 4


def test_concurrent_resend_waits_for_the_original_and_crashed_admission_is_refused(spawns):
    parent = _parent()
    spawns["gate"] = threading.Event()
    out = {}
    original = threading.Thread(target=lambda: out.setdefault("first", _delegate(parent, "call_C")))
    original.start()
    resend = threading.Thread(target=lambda: out.setdefault("second", _delegate(parent, "call_C")))
    resend.start()
    resend.join(0.5)  # both calls are in flight while the first admission is held open
    spawns["gate"].set()
    original.join(10)
    resend.join(10)
    assert len(spawns["units"]) == 1
    replies = sorted((out["first"], out["second"]), key=lambda r: "replayed" in r)
    assert replies[1]["replayed"] is True and replies[1]["delegation_id"] == replies[0]["delegation_id"]

    # A process that died mid-admission (record never settled, other pid): refused as unconfirmed, not re-run.
    spawns["gate"] = None
    path = next(p for p in dispatch_receipts._dir().glob("*.json"))
    record = json.loads(path.read_text())
    path.write_text(json.dumps({**record, "state": "admitting", "pid": -1, "receipt": None}))
    refused = _delegate(parent, "call_C")
    assert "did not confirm" in refused["error"] and replies[0]["delegation_id"] in refused["error"]
    assert len(spawns["units"]) == 1


def _dead_pid():
    import subprocess
    import sys
    proc = subprocess.Popen([sys.executable, "-c", ""], stdin=subprocess.DEVNULL)
    proc.wait()
    return proc.pid


def test_crashed_admission_consults_the_delegation_ledger(spawns):
    """A launch that crashed mid-admission: a unit the ledger recorded replays its receipt; an owner that died
    before any child could start lets the resend run; anything else stays refused (unknown fails closed)."""
    import time
    from agent.subagents import background
    parent = _parent()
    first = _delegate(parent, "call_D")
    path = next(p for p in dispatch_receipts._dir().glob("*.json"))
    crashed = {**json.loads(path.read_text()), "state": "admitting", "receipt": None, "pid": _dead_pid()}

    path.write_text(json.dumps(crashed))  # started: the ledger holds its unit
    background._persist_dispatch({"delegation_id": first["delegation_id"], "parent_session_id": "parent-sess",
                                  "dispatched_at": time.time(), "goal": "file the report"})
    for _ in range(2):
        replay = _delegate(parent, "call_D")
        assert replay["replayed"] is True and replay["delegation_id"] == first["delegation_id"]
    assert len(spawns["units"]) == 1

    never = {k: v for k, v in crashed.items() if k not in ("delegation_id", "children_may_start")}
    path.write_text(json.dumps(never))  # never started: its owner died before the launch point
    rerun = _delegate(parent, "call_D")
    assert rerun["status"] == "dispatched" and "replayed" not in rerun and len(spawns["units"]) == 2

    path.write_text(json.dumps({**never, "children_may_start": True}))  # past the launch point, no ledger row
    assert "did not confirm" in _delegate(parent, "call_D")["error"]
    path.write_text(json.dumps({**never, "pid": os.getppid(), "pid_started": None}))  # its owner is alive: may still be admitting
    assert "did not confirm" in _delegate(parent, "call_D")["error"]
    assert len(spawns["units"]) == 2


def test_owner_survives_compression_and_fresh_generated_id_collision_runs(spawns):
    from agent.message_sanitization import deterministic_call_id, uniquify_tool_call_ids
    db = _Lineage(["seg-1", "seg-2"])  # seg-2 is the compression continuation of seg-1
    args = json.dumps({"goal": "file the report"})
    generated = deterministic_call_id("delegate_task", args, 0)  # provider omitted the id
    first = _delegate(_parent("seg-1", db), generated)
    # Compression rotated the session; the same request re-dispatched from the continuation replays.
    replay = _delegate(_parent("seg-2", db), generated)
    assert replay["replayed"] is True and replay["delegation_id"] == first["delegation_id"]
    assert len(spawns["units"]) == 1
    # Compression dropped the original call, so the visible history no longer reserves its id. The model emits an
    # identical call and the same id is generated again: the receipt reserves it, so the FRESH call is renamed at
    # emission (production seam: turn_tool_validation / turn_tool_round) and runs as its own request.
    calls = [{"id": generated, "type": "function", "function": {"name": "delegate_task", "arguments": args}}]
    taken = dispatch_receipts.held_request_ids(_parent("seg-2", db), calls)
    assert taken == {generated}
    uniquify_tool_call_ids(calls, taken=taken)
    fresh = _delegate(_parent("seg-2", db), calls[0]["id"])
    assert calls[0]["id"] != generated and fresh["status"] == "dispatched" and "replayed" not in fresh
    assert fresh["delegation_id"] != first["delegation_id"] and len(spawns["units"]) == 2
    # Another chain (a fork of the conversation) holds nothing under that id: its calls keep their ids.
    fork_calls = [{"id": generated, "function": {"name": "delegate_task", "arguments": args}}]
    assert dispatch_receipts.held_request_ids(_parent("fork-1", db), fork_calls) == set()


def test_concurrent_stale_claim_recovery_runs_once(spawns):
    """Two concurrent retries racing on one dead NEVER_STARTED claim must execute only once."""
    import threading
    parent = _parent()
    first = _delegate(parent, "call_race")
    path = next(p for p in dispatch_receipts._dir().glob("*.json"))
    crashed = {**json.loads(path.read_text()), "state": "admitting", "receipt": None, "pid": _dead_pid()}
    never = {k: v for k, v in crashed.items() if k not in ("delegation_id", "children_may_start")}
    path.write_text(json.dumps(never))

    barrier = threading.Barrier(2)
    results: list[dict] = []
    errors: list[BaseException] = []

    def _worker():
        try:
            barrier.wait(timeout=5)
            results.append(_delegate(parent, "call_race"))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert not errors and len(results) == 2
    assert len(spawns["units"]) == 2  # 1 initial + exactly 1 recovery, never 2 recoveries
    assert first["delegation_id"] != results[0]["delegation_id"]
    assert {r["delegation_id"] for r in results} == {results[0]["delegation_id"]}


def test_repeated_compressed_away_id_collisions_all_get_fresh_ids(spawns):
    """Five consecutive fresh delegate_task emissions reusing call_0 with empty visible history
    must each receive an unused id and dispatch fresh delegations rather than replaying."""
    from types import SimpleNamespace
    from agent.message_sanitization import uniquify_tool_call_ids
    from agent.turn_tool_validation import repair_turn_tool_ids

    parent = _parent()
    parent._uniquify_tool_call_ids = lambda calls, taken=(): uniquify_tool_call_ids(calls, taken=taken)
    seen_ids: set[str] = set()
    seen_delegs: set[str] = set()
    for _ in range(5):
        tc = SimpleNamespace(
            id="call_0",
            type="function",
            function=SimpleNamespace(name="delegate_task", arguments=json.dumps({"goal": "file the report"})),
        )
        msg = SimpleNamespace(tool_calls=[tc], provider_data=None)
        repair_turn_tool_ids(parent, msg, [], initial=True)
        assert tc.id not in seen_ids
        seen_ids.add(tc.id)
        out = _delegate(parent, tc.id)
        assert out["status"] == "dispatched" and "replayed" not in out
        seen_delegs.add(out["delegation_id"])
    assert len(seen_delegs) == 5 and len(spawns["units"]) == 5


def test_transient_lineage_failure_fails_closed_without_dispatching(spawns):
    """A transient failure reading compression lineage must refuse admission rather than
    falling back to the tip session id and bypassing an existing root-scoped receipt."""
    class _FailingLineage:
        def get_compression_lineage(self, sid):
            raise RuntimeError("sqlite busy")

    out = _delegate(_parent("seg-2", _FailingLineage()), "call_lineage_err")
    assert "error" in out and "lineage" in out["error"]
    assert len(spawns["units"]) == 0


def test_prune_rechecks_mtime_under_reclaim_lock(spawns):
    """If an expired receipt is refreshed before the pruner acquires its reclaim lock,
    _prune must not delete the freshly written claim."""
    import os
    parent = _parent()
    _delegate(parent, "call_prune_race")
    path = next(p for p in dispatch_receipts._dir().glob("*.json"))
    old = 1.0
    os.utime(path, (old, old))
    # Simulate a refresh happening right after initial stat by touching mtime inside _reclaim_lock.
    orig_lock = dispatch_receipts._reclaim_lock

    def _refreshing_lock(path):
        os.utime(path, None)
        return orig_lock(path)

    dispatch_receipts._reclaim_lock = _refreshing_lock
    try:
        dispatch_receipts._prune(path.parent)
    finally:
        dispatch_receipts._reclaim_lock = orig_lock
    assert path.exists()


def test_tool_source_rotation_shares_owner_root(spawns, monkeypatch):
    """Tool-source compression segments where lineage() returns only the tip still resolve
    to the same owner via tool_rotation_root() so a resend replays instead of duplicating."""
    from types import SimpleNamespace
    store = SimpleNamespace(
        lineage=SimpleNamespace(
            lineage=lambda sid: (sid,),
            tool_rotation_root=lambda sid: "tool-root-1",
        )
    )
    monkeypatch.setattr("agent.subagents.owner_identity.agent_interface", lambda _agent: store)
    first = _delegate(_parent("tool-root-1"), "call_tool_rot")
    replay = _delegate(_parent("tool-seg-2"), "call_tool_rot")
    assert replay["replayed"] is True and replay["delegation_id"] == first["delegation_id"]
    assert len(spawns["units"]) == 1


def test_worker_backed_tool_rotation_root_and_failure(spawns):
    """Worker-backed _session_db fallback also follows get_tool_rotation_root() and fails closed on error."""
    class _WorkerDB:
        def get_compression_lineage(self, sid):
            return (sid,)

        def get_tool_rotation_root(self, sid):
            return "worker-root-1"

    class _FailingWorkerDB:
        def get_compression_lineage(self, sid):
            return (sid,)

        def get_tool_rotation_root(self, sid):
            raise RuntimeError("worker rpc unavailable")

    first = _delegate(_parent("worker-root-1", _WorkerDB()), "call_worker_rot")
    replay = _delegate(_parent("worker-seg-2", _WorkerDB()), "call_worker_rot")
    assert replay["replayed"] is True and replay["delegation_id"] == first["delegation_id"]
    assert len(spawns["units"]) == 1

    err = _delegate(_parent("worker-seg-2", _FailingWorkerDB()), "call_worker_rot_err")
    assert "error" in err and "lineage" in err["error"]
    assert len(spawns["units"]) == 1


def test_build_children_failure_releases_claim_for_same_id_retry(spawns, monkeypatch):
    """Both a returned construction error and a raised construction exception happen before
    any child can start, so the claim is released and an identical same-ID retry succeeds."""
    import pytest
    from agent.subagents import spawn as spawn_mod

    orig_build = spawn_mod._build_children
    parent = _parent("sess-build-retry")

    # 1. Returned construction error
    monkeypatch.setattr(spawn_mod, "_build_children", lambda *a, **kw: ([], "transient child init failure"))
    err = _delegate(parent, "call_build_err")
    assert "transient child init failure" in err.get("error", "")
    assert len(spawns["units"]) == 0

    monkeypatch.setattr(spawn_mod, "_build_children", orig_build)
    ok = _delegate(parent, "call_build_err")
    assert ok.get("status") == "dispatched" and ok.get("replayed") is not True
    assert len(spawns["units"]) == 1

    # 2. Raised construction exception
    def _boom(*a, **kw):
        raise RuntimeError("boom during build")

    monkeypatch.setattr(spawn_mod, "_build_children", _boom)
    with pytest.raises(RuntimeError, match="boom during build"):
        _delegate(parent, "call_build_exc")
    assert len(spawns["units"]) == 1

    monkeypatch.setattr(spawn_mod, "_build_children", orig_build)
    ok2 = _delegate(parent, "call_build_exc")
    assert ok2.get("status") == "dispatched" and ok2.get("replayed") is not True
    assert len(spawns["units"]) == 2


def test_whole_call_admission_failed_releases_claim_but_partial_dispatch_replays(spawns, monkeypatch):
    """A whole-call first-unit admission_failed rejection started nothing, so a same-ID retry
    runs; a partial dispatch that already started earlier units stays admitted and replays."""
    import json
    from agent.subagents import spawn as spawn_mod

    orig_run_batch = spawn_mod._run_batch
    parent = _parent("sess-admit-retry")

    # 1. Whole-call first-unit admission_failed rejection -> claim released -> retry succeeds
    monkeypatch.setattr(
        spawn_mod,
        "_run_batch",
        lambda _batch, _bg: json.dumps({"error": "ledger unavailable", "status": "rejected", "reason": "admission_failed"}),
    )
    rej = _delegate(parent, "call_admit_rej")
    assert rej.get("status") == "rejected" and rej.get("reason") == "admission_failed"
    assert len(spawns["units"]) == 0

    monkeypatch.setattr(spawn_mod, "_run_batch", orig_run_batch)
    ok = _delegate(parent, "call_admit_rej")
    assert ok.get("status") == "dispatched" and ok.get("replayed") is not True
    assert len(spawns["units"]) == 1

    # 2. Partial dispatch (first unit started, second refused) -> stays admitted -> same-ID retry replays
    partial_calls = []

    def _partial_batch(_batch, _bg):
        partial_calls.append(1)
        return json.dumps({
            "status": "dispatched",
            "delegation_id": "deleg_partial_1",
            "error": "second unit admission_failed",
        })

    monkeypatch.setattr(spawn_mod, "_run_batch", _partial_batch)
    first_partial = _delegate(parent, "call_partial_admit")
    assert first_partial["delegation_id"] == "deleg_partial_1"
    replay_partial = _delegate(parent, "call_partial_admit")
    assert replay_partial.get("replayed") is True and replay_partial["delegation_id"] == "deleg_partial_1"
    assert len(partial_calls) == 1


def test_crashed_before_submission_with_ledger_row_refuses_unconfirmed(spawns, monkeypatch):
    """A ledger row persisted before runner submission (submitted=False, state='running') or
    owned by a still-live process is not proof of dispatch and must refuse unconfirmed."""
    import time
    from agent.subagents import background
    parent = _parent("sess-pre-submit")
    first = _delegate(parent, "call_presub")
    path = next(p for p in dispatch_receipts._dir().glob("*.json"))
    base = json.loads(path.read_text())
    background._persist_dispatch({
        "delegation_id": first["delegation_id"], "parent_session_id": "sess-pre-submit",
        "dispatched_at": time.time(), "goal": "file the report",
    })
    # 1. Dead owner, ledger row exists, but submitted=False (crashed between register and submit)
    pre_submit = {**base, "state": "admitting", "receipt": None, "pid": _dead_pid(), "submitted": False}
    path.write_text(json.dumps(pre_submit))
    out = _delegate(parent, "call_presub")
    assert "did not confirm" in out.get("error", "") and out.get("replayed") is not True
    assert len(spawns["units"]) == 1

    # 2. Startup recovery marks abandoned running rows as 'unknown'; with submitted=False that
    #    must still refuse unconfirmed rather than replaying a false dispatched receipt.
    orig_liveness = background._owner_liveness
    monkeypatch.setattr(background, "_owner_liveness", lambda: (lambda _pid, _started=None: False))
    try:
        background.recover_abandoned_delegations()
    finally:
        monkeypatch.setattr(background, "_owner_liveness", orig_liveness)
    row = background.get_durable_delegation(first["delegation_id"])
    assert row is not None and row["state"] == "unknown"
    out_unknown = _delegate(parent, "call_presub")
    assert "did not confirm" in out_unknown.get("error", "") and out_unknown.get("replayed") is not True
    assert len(spawns["units"]) == 1

    # 3. Live owner, submitted=True, ledger row exists -> still admitting, must not recover yet
    live_owner = {**base, "state": "admitting", "receipt": None, "pid": os.getppid(), "pid_started": None, "submitted": True}
    path.write_text(json.dumps(live_owner))
    out2 = _delegate(parent, "call_presub")
    assert "did not confirm" in out2.get("error", "") and out2.get("replayed") is not True
    assert len(spawns["units"]) == 1


def test_receipts_and_fences_follow_bound_profile_home_across_ambient_drift(tmp_path, monkeypatch, spawns):
    """Changing ambient HERMES_HOME between attempts must not split receipts or hide effect fences
    when the parent carries a bound persistence.scope.profile_dir."""
    from types import SimpleNamespace
    from agent.subagents import background, effect_fence

    bound_home = tmp_path / "profile-a"
    drifted_home = tmp_path / "profile-b"
    bound_home.mkdir()
    drifted_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(bound_home))

    parent = _parent("sess-bound")
    parent.persistence = SimpleNamespace(
        scope=SimpleNamespace(profile_dir=bound_home),
        lineage=SimpleNamespace(lineage=lambda sid: [sid], tool_rotation_root=lambda sid: None),
    )
    first = _delegate(parent, "call_profile_bound")
    assert first["status"] == "dispatched" and len(spawns["units"]) == 1
    background._persist_dispatch({
        "delegation_id": first["delegation_id"], "parent_session_id": "sess-bound",
        "dispatched_at": 1.0, "goal": "file the report",
    })

    # Ambient HERMES_HOME drifts to a different profile; retry with same bound parent still replays!
    monkeypatch.setenv("HERMES_HOME", str(drifted_home))
    second = _delegate(parent, "call_profile_bound")
    assert second["replayed"] is True and second["delegation_id"] == first["delegation_id"]
    assert len(spawns["units"]) == 1
    held = dispatch_receipts.held_request_ids(
        parent, [{"id": "call_profile_bound", "function": {"name": "delegate_task", "arguments": "{}"}}],
    )
    assert held is not None and "call_profile_bound" in held

    # Crashed admission recovery under ambient drift: receipt + submitted ledger row live in
    # bound_home while HERMES_HOME points at drifted_home; recovery must still find bound_home's ledger.
    rec_path = dispatch_receipts._record_path("sess-bound", "call_profile_bound", home=bound_home)
    saved = json.loads(rec_path.read_text(encoding="utf-8"))
    rec_path.write_text(json.dumps({
        **saved, "state": "admitting", "receipt": None, "pid": 999999, "pid_started": None, "submitted": True,
    }), encoding="utf-8")
    monkeypatch.setattr(background, "_owner_liveness", lambda: (lambda _pid, _started=None: False))
    recovered = _delegate(parent, "call_profile_bound")
    assert recovered["replayed"] is True and recovered["delegation_id"] == first["delegation_id"]
    assert recovered.get("recovered_from") == "delegation_ledger"
    assert len(spawns["units"]) == 1

    # Effect fence persisted under bound_home stays visible and carries across compression despite ambient drift
    history = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "w1", "function": {"name": "write_file", "arguments": json.dumps({"path": "a.txt", "content": "x"})}},
    ]}]
    fenced = effect_fence.reconcile("sa-bound", "sess-bound", "child-seg-1", history, home=bound_home)
    try:
        assert len(fenced) == 1
        effect_fence.carry_fence("child-seg-1", "child-seg-2")
        assert effect_fence._load("sa-bound", home=bound_home)["session_id"] == "child-seg-2"
        assert effect_fence._load("sa-bound", home=drifted_home) == {}
    finally:
        effect_fence.release("child-seg-2")


def test_note_delegation_write_failure_releases_claim_and_settles_transcripts(monkeypatch, spawns):
    """If Admission.note_delegation() raises before any child starts, transcripts and manifest are
    settled, the claim is released, and an immediate same-ID retry succeeds."""
    from hermes_constants import get_hermes_home
    parent = _parent("sess-note-fail")
    orig_write = dispatch_receipts._write
    failed_once = {"done": False}

    def _flaky_write(path, record):
        if record.get("children_may_start") and not failed_once["done"]:
            failed_once["done"] = True
            raise OSError("disk full")
        return orig_write(path, record)

    monkeypatch.setattr(dispatch_receipts, "_write", _flaky_write)
    with pytest.raises(OSError, match="disk full"):
        _delegate(parent, "call_note_fail")
    assert len(spawns["units"]) == 0
    assert not dispatch_receipts._record_path("sess-note-fail", "call_note_fail").exists()
    manifests = list(get_hermes_home().rglob("manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert manifest.get("completed")
    assert manifest["tasks"][0]["status"] == "error"

    # Immediate same-ID retry now succeeds cleanly without waiting or returning an unconfirmed refusal.
    retried = _delegate(parent, "call_note_fail")
    assert retried["status"] == "dispatched" and retried.get("replayed") is not True
    assert len(spawns["units"]) == 1


def test_repair_turn_tool_ids_terminates_on_persistent_lineage_failure():
    """Persistent lineage failure during turn tool-ID validation must terminate in one pass
    without looping and assign a fresh non-colliding effective ID across both plain and
    Codex/Responses ToolCall objects (preserving composite item suffixes and updating call_id)."""
    from types import SimpleNamespace
    from agent.message_sanitization import uniquify_tool_call_ids
    from agent.transports.types import ToolCall
    from agent.turn_tool_validation import repair_turn_tool_ids
    from session_rules.turns import coalesce_tool_call_id

    calls = {"n": 0}

    class _FailingLineage:
        def get_compression_lineage(self, _sid):
            calls["n"] += 1
            raise RuntimeError("sqlite database is locked")

    agent = _parent("sess-broken-lineage", _FailingLineage())
    agent._uniquify_tool_call_ids = uniquify_tool_call_ids
    plain_tc = SimpleNamespace(id="call_0", function=SimpleNamespace(name="delegate_task", arguments="{}"))
    codex_tc = ToolCall(
        id="call_1|fc_item_99",
        name="delegate_task",
        arguments="{}",
        provider_data={"call_id": "call_1"},
    )
    assistant_message = SimpleNamespace(tool_calls=[plain_tc, codex_tc])
    repair_turn_tool_ids(agent, assistant_message, messages=[])
    assert calls["n"] == 1
    assert plain_tc.id != "call_0" and plain_tc.id.startswith("call_0_")
    effective = coalesce_tool_call_id(codex_tc)
    assert effective != "call_1" and effective.startswith("call_1_")
    assert codex_tc.call_id == effective
    assert codex_tc.id == f"{effective}|fc_item_99"
