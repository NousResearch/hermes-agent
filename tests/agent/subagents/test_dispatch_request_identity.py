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
