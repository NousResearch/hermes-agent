"""The stdio TUI keeps reading RPCs while ``rollback.restore`` waits for the checkpoint store lock.

The stdio backend has one reader thread (``tui_gateway.entry``): an inline handler blocks every later
request (interrupts, approval answers, other sessions) until it returns. A whole-tree rollback can wait
up to the git timeout for another session's snapshot, so ``rollback.restore`` runs on the RPC pool.
Off the reader, prompts for the same chat keep arriving while git restores. The restore holds the chat's
one turn reservation from admission through the history rewind: those prompts queue and run after it,
so no turn writes between the undo snapshot and the checkout (which would overwrite that write).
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


def test_history_write_during_restore_is_not_rewound(project, monkeypatch):
    """A history write that bypasses turn admission while git restores keeps its rows: the rewind is fenced
    on "history unchanged since admission", like the owner's revision fence."""
    work, mgr = project
    now = time.time()
    history = [{"role": "user", "content": "made the edit", "timestamp": now},
               {"role": "assistant", "content": "done", "timestamp": now}]
    session = _session(mgr, work, history=list(history))
    server._sessions["sid"] = session
    real_restore = cpm.CheckpointManager.restore

    def restore_then_turn_starts(self, *args, **kwargs):
        result = real_restore(self, *args, **kwargs)
        with session["history_lock"]:  # a writer that never went through prompt.submit's admission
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


# ── the restore holds the chat's turn reservation (P1: rollback overwrote a new turn's writes) ──────────

def _turn_history():
    now = time.time()
    return [{"role": "user", "content": "made the edit", "timestamp": now},
            {"role": "assistant", "content": "done", "timestamp": now}]


class _Harness:
    """Real ``rollback.restore`` on the pool, paused after the undo snapshot and before the checkout; real
    ``prompt.submit`` / ``session.interrupt`` / ``ping`` beside it. The turn body is the only fake: it writes
    the project file and commits its history rows, and records whether the restore was paused meanwhile."""

    def __init__(self, monkeypatch, work, mgr, *, gap=None):
        self.work, self.turns, self.paused, self.release = work, [], threading.Event(), threading.Event()
        real_gap = cpm.undo_gap

        def pause_then_gap(*args, **kwargs):
            self.paused.set()
            assert self.release.wait(10), "test never released the restore"
            return gap if gap is not None else real_gap(*args, **kwargs)
        monkeypatch.setattr(cpm, "undo_gap", pause_then_gap)

        def fake_turn(rid, sid, session, text, *args, **kwargs):
            during = self.paused.is_set() and not self.release.is_set()
            if sid == "sid":
                self.work.joinpath("main.py").write_text(f"turn: {text}\n", encoding="utf-8")
            with session["history_lock"]:
                session["history"] += [{"role": "user", "content": text, "timestamp": time.time()},
                                       {"role": "assistant", "content": "REPLY", "timestamp": time.time()}]
                session["history_version"] += 1
                session["running"] = False
            self.turns.append((sid, text, during))
        monkeypatch.setattr(server, "_run_prompt_submit", fake_turn)
        monkeypatch.setattr(server, "_run_after_agent_ready", fake_turn)
        for name, value in {
            "_ensure_active_session_slot": lambda *a, **k: None, "_legacy_group_fence_error": lambda *a, **k: None,
            "_reattach_refusal": lambda *a, **k: None, "_session_uses_compute_host": lambda *a, **k: False,
            "_persist_session_row_for_submit": lambda *a, **k: None, "_persist_queued_user_row": lambda *a, **k: None,
            "_replace_queued_user_row_for_turn": lambda *a, **k: None,
            "_restart_completed_failed_agent_build": lambda *a, **k: True, "_load_busy_input_mode": lambda: "interrupt",
            "_emit": lambda *a, **k: None, "_session_info": lambda agent, session: {"running": bool(session["running"])},
            "_clear_pending": lambda *a, **k: None, "_announce_cancelled_gateway_approvals": lambda *a, **k: None,
        }.items():
            monkeypatch.setattr(server, name, value)
        agent = types.SimpleNamespace(
            _checkpoint_mgr=mgr, session_id="", _supports_active_turn_redirect=True,
            redirect=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no live turn to redirect")),
            interrupt=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no live turn to interrupt")))
        self.session = _session(mgr, work, agent=agent, history=_turn_history())
        server._sessions["sid"] = self.session
        self.transport = _Transport()

    def start_restore(self):
        assert server.dispatch(_restore_req(), self.transport) is None  # pool-routed
        assert self.paused.wait(10), "restore never reached the undo snapshot"

    def submit(self, text, sid="sid"):
        return server.handle_request({"jsonrpc": "2.0", "id": f"p-{text}", "method": "prompt.submit",
                                      "params": {"session_id": sid, "text": text}})

    def finish(self):
        self.release.set()
        deadline = time.time() + 30
        while time.time() < deadline and not any(f.get("id") == "r1" for f in self.transport.frames):
            time.sleep(0.01)
        return next(f for f in self.transport.frames if f.get("id") == "r1")

    def main_py(self):
        return self.work.joinpath("main.py").read_text(encoding="utf-8")


def test_same_chat_prompts_queue_until_restore_and_rewind_finish(project, monkeypatch):
    work, mgr = project
    h = _Harness(monkeypatch, work, mgr)
    server._sessions["other"] = _session(mgr, work, history=[])
    try:
        h.start_restore()
        # Between the undo snapshot and the checkout: competing same-chat prompts queue, nothing writes.
        first, second = h.submit("new prompt"), h.submit("and this")
        assert first["result"]["status"] == "queued", first
        assert second["result"]["status"] == "queued", second
        assert [t for t in h.turns if t[0] == "sid"] == [], "a same-chat turn ran while the restore was paused"
        assert h.main_py() == "after\n"
        # Readers and unrelated chats are not held up.
        pong = server.dispatch({"jsonrpc": "2.0", "id": "ping", "method": "ping", "params": {}}, h.transport)
        assert pong["result"]["pong"] is True
        assert h.submit("elsewhere", sid="other")["result"]["status"] == "streaming"
        assert ("other", "elsewhere", True) in h.turns
        reply = h.finish()
    finally:
        h.release.set()
        server._sessions.pop("other", None)
    assert reply["result"]["success"] is True and reply["result"]["history_removed"] == 2, reply
    # The queue drained after the rewind as ONE turn, whose write survives the checkout.
    sid_turns = [t for t in h.turns if t[0] == "sid"]
    assert len(sid_turns) == 1 and sid_turns[0][2] is False, h.turns
    assert "new prompt" in sid_turns[0][1] and "and this" in sid_turns[0][1]
    assert h.main_py() == f"turn: {sid_turns[0][1]}\n"
    assert [m["content"] for m in h.session["history"]] == [sid_turns[0][1], "REPLY"]
    assert h.session["running"] is False and "_turnless_hold" not in h.session


def test_stop_during_restore_keeps_the_hold_and_later_prompts_run_after(project, monkeypatch):
    work, mgr = project
    h = _Harness(monkeypatch, work, mgr)
    try:
        h.start_restore()
        assert h.submit("before stop")["result"]["status"] == "queued"
        stop = server.handle_request({"jsonrpc": "2.0", "id": "s1", "method": "session.interrupt",
                                      "params": {"session_id": "sid"}})
        assert "error" not in stop, stop
        assert h.session["running"] is True, "Stop released the restore's reservation"
        assert h.submit("after stop")["result"]["status"] == "queued"
        assert h.turns == [] and h.main_py() == "after\n"
        reply = h.finish()
    finally:
        h.release.set()
    assert reply["result"]["success"] is True, reply
    # Stop purged what was queued before it (its usual contract); the later prompt ran once, after release.
    assert [(t[1], t[2]) for t in h.turns] == [("after stop", False)]
    assert h.main_py() == "turn: after stop\n"


@pytest.mark.parametrize("failure", ["refused", "rewind_raises"])
def test_failed_restore_releases_the_hold_and_drains(project, monkeypatch, failure):
    work, mgr = project
    h = _Harness(monkeypatch, work, mgr, gap="damaged object" if failure == "refused" else None)
    if failure == "rewind_raises":
        def boom(*a, **k):
            raise ValueError("store refused the rewind")
        monkeypatch.setattr(server, "_rewind_active_session_history", boom)
    try:
        h.start_restore()
        assert h.submit("queued prompt")["result"]["status"] == "queued"
        assert h.turns == []
        reply = h.finish()
    finally:
        h.release.set()
    if failure == "refused":
        assert reply["result"]["success"] is False, reply
    else:
        assert reply["error"]["code"] == 5021 and "rewind failed" in reply["error"]["message"], reply
    assert h.session["running"] is False and "_turnless_hold" not in h.session
    assert [(t[1], t[2]) for t in h.turns] == [("queued prompt", False)]
    assert h.main_py() == "turn: queued prompt\n"


def test_chat_closed_during_restore_releases_without_running_the_queue(project, monkeypatch):
    work, mgr = project
    h = _Harness(monkeypatch, work, mgr)
    try:
        h.start_restore()
        assert h.submit("queued prompt")["result"]["status"] == "queued"
        assert server._pop_session_by_id("sid") is h.session  # shutdown / session.close detaches it
        reply = h.finish()
    finally:
        h.release.set()
    assert reply["result"]["success"] is True, reply
    assert h.turns == [] and h.main_py() == "before\n"
    assert h.session["running"] is False and "_turnless_hold" not in h.session


def test_whole_tree_restore_mid_turn_is_refused_and_touches_nothing(project):
    work, mgr = project
    session = _session(mgr, work, history=_turn_history(), running=True)
    server._sessions["sid"] = session
    resp = server.handle_request(_restore_req())
    assert resp["error"]["code"] == 4009, resp
    assert (work / "main.py").read_text(encoding="utf-8") == "after\n"
    assert session["running"] is True and len(session["history"]) == 2 and "_turnless_hold" not in session
