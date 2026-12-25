"""The stdio TUI keeps reading RPCs while ``rollback.restore`` waits for the checkpoint store lock.

The stdio backend has one reader thread (``tui_gateway.entry``): an inline handler blocks every later
request (interrupts, approval answers, other sessions) until it returns. A whole-tree rollback can wait
up to the git timeout for another session's snapshot, so ``rollback.restore`` runs on the RPC pool.
Off the reader, a turn can start while the restore runs; the transcript rewind then must not cut it.
"""

import shutil
import threading
import time
import types

import pytest

import agent.checkpoints.manager as cpm
from hermes_cli import runtime_state
from agent.checkpoints.pruning import store_lock
from tui_gateway import server

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git required for /rollback")


class _Transport:
    def __init__(self):
        self.frames, self.got = [], threading.Event()

    def write(self, obj):
        self.frames.append(obj)
        self.got.set()
        return True

    def close(self):
        pass


def _session(mgr, cwd, **extra):
    return {"agent": types.SimpleNamespace(_checkpoint_mgr=mgr), "session_key": "", "history": [],
            "history_lock": threading.Lock(), "history_version": 0, "running": False, "cwd": str(cwd),
            "attached_images": [], "image_counter": 0, "cols": 80, "slash_worker": None, **extra}


@pytest.fixture()
def project(tmp_path):
    work = tmp_path / "project"
    work.mkdir()
    (work / "main.py").write_text("before\n", encoding="utf-8")
    mgr = cpm.CheckpointManager(enabled=True, max_snapshots=50)
    assert mgr.ensure_checkpoint(str(work), "baseline") is True
    (work / "main.py").write_text("after\n", encoding="utf-8")
    yield work, mgr
    server._sessions.pop("sid", None)


@pytest.fixture()
def lock_waits(monkeypatch):
    waiting = threading.Event()
    real = runtime_state._lock

    def spy(fd, *args, **kwargs):
        if kwargs.get("wait"):
            waiting.set()
        return real(fd, *args, **kwargs)
    monkeypatch.setattr(runtime_state, "_lock", spy)
    return waiting


def _hold_store_lock(held, release, out):
    with store_lock(cpm._resolve_checkpoint_base()):
        held.set()
        out["released_by_reader"] = release.wait(timeout=5)


def _restore_req(**params):
    return {"jsonrpc": "2.0", "id": "r1", "method": "rollback.restore",
            "params": {"session_id": "sid", "hash": "1", "all": True, **params}}


def test_reader_answers_the_next_rpc_while_rollback_waits_for_the_store_lock(project, lock_waits):
    work, mgr = project
    server._sessions["sid"] = _session(mgr, work)
    held, release, out, transport = threading.Event(), threading.Event(), {}, _Transport()
    holder = threading.Thread(target=_hold_store_lock, args=(held, release, out), daemon=True)
    holder.start()
    assert held.wait(5)
    # The stdio reader: dispatch the restore, then the next request on the same thread.
    first = server.dispatch(_restore_req(), transport)
    assert lock_waits.wait(5)
    pong = server.dispatch({"jsonrpc": "2.0", "id": "p1", "method": "ping", "params": {}}, transport)
    if pong and pong.get("result", {}).get("pong"):
        release.set()  # answered while the lock is still held
    holder.join(10)
    assert out["released_by_reader"] is True, "the stdio reader was blocked while rollback.restore waited"
    assert first is None  # routed to the pool; the worker writes the reply itself
    assert transport.got.wait(30)
    reply = transport.frames[-1]
    assert reply["id"] == "r1" and reply["result"]["success"] is True, reply
    assert (work / "main.py").read_text(encoding="utf-8") == "before\n"


def test_turn_started_during_restore_is_not_rewound(project, monkeypatch):
    """A prompt admitted while the restore ran (the reader is free now) keeps its turn: the rewind is
    fenced on "no turn running and history unchanged since admission", like the owner's revision fence."""
    work, mgr = project
    now = time.time()
    history = [{"role": "user", "content": "made the edit", "timestamp": now},
               {"role": "assistant", "content": "done", "timestamp": now}]
    session = _session(mgr, work, history=list(history))
    server._sessions["sid"] = session
    real_restore = cpm.CheckpointManager.restore

    def restore_then_turn_starts(self, *args, **kwargs):
        result = real_restore(self, *args, **kwargs)
        with session["history_lock"]:  # prompt.submit's admission, on another thread
            session["running"] = True
            session["history"].append({"role": "user", "content": "new prompt", "timestamp": time.time()})
            session["history_version"] += 1
        return result
    monkeypatch.setattr(cpm.CheckpointManager, "restore", restore_then_turn_starts)
    resp = server.handle_request(_restore_req())
    assert "error" in resp and "not rewound" in resp["error"]["message"], resp
    assert [m["content"] for m in session["history"]] == ["made the edit", "done", "new prompt"]
    assert (work / "main.py").read_text(encoding="utf-8") == "before\n"


def test_idle_rollback_still_rewinds_the_turn_that_made_the_checkpoint(project):
    """Control for the fence: with no turn in between, main's rewind still runs."""
    work, mgr = project
    now = time.time()
    session = _session(mgr, work, history=[{"role": "user", "content": "made the edit", "timestamp": now},
                                           {"role": "assistant", "content": "done", "timestamp": now}])
    server._sessions["sid"] = session
    resp = server.handle_request(_restore_req())
    assert resp["result"]["success"] is True and resp["result"]["history_removed"] == 2, resp
    assert session["history"] == []
