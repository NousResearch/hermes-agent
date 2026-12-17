"""A wake for a ``local`` (CLI/TUI) subscription must survive a gateway that dies before the wake turn ran.

Nothing on the path under test is faked: a real ``GatewayRunner``, a real ``SessionAuthority`` over a real
``state.db`` (``session_admissions``), a real local session, the real Kanban notifier tick over a real board
DB, the real FIFO drain and the real boot recovery. Only the leader's model turn is a stand-in
(``runner._handle_message``), which records each turn it runs in ``turns.log``.

The cursor of a local wake subscription is tied to the durable outcome of the wake's own admission. The wake
is admitted under a deterministic token ``lw.<sub>.<cursor read>.<upto>.<group>.<attempt>``; the cursor moves
only once every group of the batch settled ``completed``/``steered``; an admission that boot recovery settled
``interrupted`` (never replayed natively) is admitted again as the next attempt.

``test_restart_*`` run each gateway life in its own Python process: the first life dies by ``os._exit`` at the
crash point; the second is a fresh interpreter that boots from the files alone.
"""
import asyncio
import contextlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

# Imported at collection, like the suite's other gateway tests: ``gateway.run`` runs hermes_bootstrap,
# whose one-time manifest read the home I/O guard would refuse inside a test body.
import gateway.run
import gateway.session_authority
import gateway.session_local_recovery
import hermes_state
from hermes_cli import kanban_db, kanban_db_connect, kanban_db_notify
from tests.waiting import async_wait_until

ROOT = Path(__file__).resolve().parents[2]
CRASH_RC = 17
MIXED = ("changes_requested", "blocked", "completed")


# ---------------------------------------------------------------------------- shared harness

def _env(home):
    os.environ["HERMES_HOME"] = str(home)
    os.environ["HERMES_KANBAN_DB"] = str(Path(home) / "kanban.db")
    for name in ("HERMES_DELEGATED_CHILD", "HERMES_SINGLE_QUERY_SESSION", "HERMES_KANBAN_HOME"):
        os.environ.pop(name, None)


def _log_turn(home, **row):
    with open(Path(home) / "turns.log", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({**row, "pid": os.getpid()}) + "\n")


def _turns(home):
    path = Path(home) / "turns.log"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _handler(home, gate=None, fail=None):
    """The leader's model turn: records the wake text it ran (``turns.log``), completes."""
    async def answer(event):
        from gateway.session_results import execution_result
        if os.environ.get("LOCAL_WAKE_CRASH") == "turn":
            _log_turn(home, text=event.text, phase="started")
            os._exit(CRASH_RC)  # the gateway dies during the leader's turn
        if gate is not None:
            await gate.wait()
        if fail is not None and fail():
            raise RuntimeError("turn failed")
        _log_turn(home, text=event.text, phase="completed")
        captured = execution_result.get()
        if captured is not None:
            captured["result"] = {"final_response": "ok", "completed": True, "messages": []}
        return "ok"
    return answer


async def _boot(home, instance, handler):
    """One gateway life on ``home``: the real boot recovery, then the startup scheduling of the
    restored local FIFOs (``gateway/run_runtime.py:406``)."""
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_local_recovery import recover_local_sessions
    from persistence.core.context import ProfileScope
    from persistence_assembly import open_persistence
    runner = GatewayRunner(GatewayConfig(sessions_dir=Path(home) / "sessions"))
    # Pin a persistence handle on this home.
    persistence = open_persistence(ProfileScope(Path(home), "default"), eager=True)
    runner.session_store._db = runner._session_db = persistence
    runner._kanban_dispatcher_lock_handle = object()
    runner._handle_message = handler
    authority = await initialize_session_authority(runner, profile_id="default", instance_id=instance,
                                                   persistence=persistence)
    recover_local_sessions(authority, schedule=True)
    return runner, authority, _StateReader(home, persistence)


def _create_leader_session(authority):
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    viewer = SessionActor("leader", "default", frozenset({"session:create", "session:submit", "session:read"}), "viewer")
    ref = create_local_session(authority, viewer, dict(request_id="cli", source="cli", model="fixture", toolsets=[]))
    return authority.sessions[ref.session_id]


def _subscribe(live, kinds, title="ALFA-1 merge"):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title=title, assignee="leader")
        kbn.add_notify_sub(conn, task_id=tid, platform="local", chat_id=live.source.chat_id, chat_type="dm",
                           user_id=live.source.user_id, delivery_mode="notify+wake")
    finally:
        conn.close()
    _append_events(tid, kinds)
    return tid


def _append_events(tid, kinds):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    conn = kbc.connect()
    try:
        for kind in kinds:
            if kind == "completed":
                kb.complete_task(conn, tid, summary="approved by reviewer")
            elif kind == "archived":
                assert kb.archive_task(conn, tid)
            elif kind == "blocked":
                with kb.write_txn(conn):
                    kb._append_event(conn, tid, kind, {"kind": "capability", "reason": "acceptance invalid"})
            else:
                with kb.write_txn(conn):
                    kb._append_event(conn, tid, kind, {"reason": "missing README line",
                                                       "implementer": "leader", "reviewer": "reviewer"})
    finally:
        conn.close()


async def _tick(runner):
    """One real notifier tick (``_kanban_notifier_watcher``), on this runner and its counters."""
    real_sleep = asyncio.sleep

    async def skip_startup_delay(delay, *args, **kwargs):
        if delay == 5:
            return
        await real_sleep(delay, *args, **kwargs)

    async def stop(_interval):
        runner._running = False

    previous = runner._running
    runner._running = True
    runner._sleep_between_ticks = stop
    asyncio.sleep = skip_startup_delay
    try:
        await runner._kanban_notifier_watcher(interval=1)
    finally:
        asyncio.sleep = real_sleep
        runner._running = previous


class _StateReader:
    """Reads the durable ``state.db`` rows with a read-only sqlite3 connection. ``close`` releases the authority's persistence handle."""

    def __init__(self, home, persistence=None):
        self.path = Path(home) / "state.db"
        self._persistence = persistence

    @contextlib.contextmanager
    def _read_ctx(self):
        if self._persistence is not None:
            self._persistence.ready()  # the store opens lazily: never let this reader create state.db first
        if not self.path.is_file():
            raise RuntimeError(f"no store at {self.path}")
        conn = sqlite3.connect(str(self.path), timeout=10)  # SELECT only, after the store created the file
        try:
            yield conn
        finally:
            conn.close()

    def close(self):
        if self._persistence is not None:
            with contextlib.suppress(Exception):
                self._persistence.close()


async def _settle(db, timeout=20.0):
    """Wait until no admission is queued/started (every FIFO idle)."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        with db._read_ctx() as conn:
            busy = conn.execute("SELECT COUNT(*) FROM session_admissions WHERE status IN ('queued','started')").fetchone()[0]
        if not busy:
            return
        if loop.time() > deadline:
            raise AssertionError("FIFO never settled")
        await asyncio.sleep(0.05)


async def _ticks(runner, db, n=3):
    for _ in range(n):
        await _tick(runner)
        await _settle(db)


def _state(home):
    """Durable state only: the board cursor and every admission row (state.db), plus turns.log."""
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn
    ids = json.loads((Path(home) / "ids.json").read_text())
    conn = kbc.connect()
    try:
        subs = kbn.list_notify_subs(conn, task_id=ids["tid"])
        cursor = None if not subs else int(subs[0]["last_event_id"])
        top = int(conn.execute("SELECT MAX(id) FROM task_events WHERE task_id = ?", (ids["tid"],)).fetchone()[0])
    finally:
        conn.close()
    db = _StateReader(home)
    try:
        with db._read_ctx() as c:
            rows = [{"request_id": r[0], "status": r[1], "outcome": r[2], "text": json.loads(r[3]).get("text")}
                    for r in c.execute("SELECT request_id, status, outcome, payload_json FROM session_admissions "
                                       "WHERE principal_id LIKE 'automation:%' ORDER BY seq")]
    finally:
        db.close()
    for row in rows:
        ident = json.loads(row["request_id"])
        row["producer"], row["token"] = ident[0], ident[2]
    return {"cursor": cursor, "max_event": top, "subscribed": bool(subs), "admissions": rows, "turns": _turns(home)}


def _wake_rows(state):
    return [r for r in state["admissions"] if r["producer"] == "kanban-wake"]


def _label(row):
    return row["token"].split(".")[4] if row["token"].startswith("lw.") else None


def _status_word(kind):
    from agent.i18n import t
    return t(f"gateway.kanban.wake.{kind}")


# ---------------------------------------------------------------------------- subprocess lives

async def _life_setup(home, kinds):
    _runner, authority, db = await _boot(home, "setup", _handler(home))
    try:
        live = _create_leader_session(authority)
        tid = _subscribe(live, kinds)
        (Path(home) / "ids.json").write_text(json.dumps({"tid": tid, "sid": live.source.chat_id}))
    finally:
        db.close()


async def _life_run(home, crash):
    os.environ["LOCAL_WAKE_CRASH"] = crash
    if os.environ.get("LOCAL_WAKE_SPLIT") == "1":
        import gateway.warning_notifications as wn
        wn.warning_notifications_enabled = lambda *a, **k: False  # diagnostic and result wakes split
    # Automation admissions go through the store's admissions repository; the crash points wrap it,
    # for automation principals only.
    from persistence.sqlite.authority.admissions import SQLiteAdmissionRepository
    real_admit = SQLiteAdmissionRepository.admit
    calls = []

    def admit(self, *args, **kwargs):
        if not str(kwargs.get("principal_id", "")).startswith("automation:"):
            return real_admit(self, *args, **kwargs)
        calls.append(1)
        if crash == "before_admission" or (crash == "between_wakes" and len(calls) == 2):
            os._exit(CRASH_RC)  # dies before this admission's transaction
        row = real_admit(self, *args, **kwargs)
        if crash == "after_admission":
            os._exit(CRASH_RC)  # the admission committed; nothing after it ran
        return row
    SQLiteAdmissionRepository.admit = admit
    _injection_points(crash)
    runner, authority, db = await _boot(home, f"life-{os.getpid()}", _handler(home))
    if crash == "claim":
        async def die_after_claim(*args, **kwargs):
            os._exit(CRASH_RC)  # claim_session_input committed 'started'; the turn never executes
        authority._execute_claimed = die_after_claim
    try:
        if crash.startswith("errors_"):
            await _ticks(runner, db, 14)  # past MAX_SEND_FAILURES (12) on one runner and one counter
            os._exit(CRASH_RC)  # then the process dies: only the files survive
        await _ticks(runner, db, 4)
    finally:
        db.close()


def _injection_points(crash):
    """Failure injection and the archive-removal crash windows for one life."""
    if crash == "errors_wake":
        import gateway.session_automation as automation

        def broken(*args, **kwargs):
            raise RuntimeError("injected wake infrastructure error")
        automation.route_wake_rows = broken  # read by _deliver_local_tied: not a WakeNotAccepted
    elif crash == "errors_ping":
        from gateway.session_local import LocalSessionAdapter

        async def broken_send(self, *args, **kwargs):
            raise RuntimeError("injected local send error")
        LocalSessionAdapter.send = broken_send  # the ping leg of notify+wake
    elif crash in ("before_cas", "after_cas"):
        from gateway.kanban_watchers_notifier import _KanbanNotification
        name = "advance_from_read" if crash == "before_cas" else "unsub_if_archive_consumed"

        async def die(self, *args, **kwargs):
            os._exit(CRASH_RC)  # before_cas: the admission completed; after_cas: the CAS committed
        setattr(_KanbanNotification, name, die)


def _life(home, *args, split=False):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["LOCAL_WAKE_SPLIT"] = "1" if split else "0"
    proc = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), *args, str(home)],
                          cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=180, check=False)
    return proc


def _restart_case(tmp_path, monkeypatch, crash, kinds=("completed",), split=False):
    home = tmp_path / "home"
    home.mkdir()
    setup = _life(home, "setup", ",".join(kinds))
    assert setup.returncode == 0, setup.stderr[-4000:]
    monkeypatch.setenv("HERMES_HOME", str(home))  # this process only reads the files back
    monkeypatch.setenv("HERMES_KANBAN_DB", str(home / "kanban.db"))
    before = _state(home)
    died = _life(home, "run", crash, split=split)
    assert died.returncode == CRASH_RC, (died.returncode, died.stderr[-4000:])
    after_crash = _state(home)
    second = _life(home, "run", "none", split=split)  # a fresh interpreter: only the files survive
    assert second.returncode == 0, second.stderr[-4000:]
    return before, after_crash, _state(home)


# ---------------------------------------------------------------------------- restart tests

def test_restart_w1_crash_before_admission(tmp_path, monkeypatch):
    before, crashed, final = _restart_case(tmp_path, monkeypatch, "before_admission")
    assert crashed["cursor"] == before["cursor"] and _wake_rows(crashed) == []
    rows = _wake_rows(final)
    assert [(r["status"], r["outcome"]) for r in rows] == [("terminal", "completed")]
    assert [t["phase"] for t in final["turns"]] == ["completed"]
    assert final["cursor"] == final["max_event"] > before["cursor"]


def test_restart_w2_admission_committed_runs_once(tmp_path, monkeypatch):
    """W2 is a redelivery CONDITIONED on the durable admission: the queued row survives the death
    and is the delivery; the next life reads it back and admits nothing new."""
    before, crashed, final = _restart_case(tmp_path, monkeypatch, "after_admission")
    assert crashed["cursor"] == before["cursor"]
    assert [(r["status"], r["outcome"]) for r in _wake_rows(crashed)] == [("queued", None)]
    rows = _wake_rows(final)
    assert [(r["token"], r["status"], r["outcome"]) for r in rows] == [
        (_wake_rows(crashed)[0]["token"], "terminal", "completed")], "one admission, no duplicate"
    assert [t["phase"] for t in final["turns"]] == ["completed"]
    assert final["cursor"] == final["max_event"]


@pytest.mark.parametrize("crash", ["claim", "turn"])
def test_restart_crash_after_fifo_claim_redelivers(tmp_path, monkeypatch, crash):
    """the FIFO claim committed 'started' (and, for ``turn``, the leader's turn began); the
    process dies. The next boot settles it ``interrupted`` without replay (session_unattended_unknown);
    the notifier reads that outcome back, admits attempt 1, which runs; only then the cursor moves."""
    before, crashed, final = _restart_case(tmp_path, monkeypatch, crash)
    assert crashed["cursor"] == before["cursor"], "the cursor must not move before the turn completes"
    assert [(r["status"], r["outcome"]) for r in _wake_rows(crashed)] == [("started", None)]
    rows = _wake_rows(final)
    assert [(r["token"].rsplit(".", 1)[1], r["status"], r["outcome"]) for r in rows] == [
        ("0", "terminal", "interrupted"), ("1", "terminal", "completed")]
    assert rows[0]["text"] == rows[1]["text"], "the same batch is admitted again"
    expected = ["completed"] if crash == "claim" else ["started", "completed"]
    assert [t["phase"] for t in final["turns"]] == expected
    assert final["cursor"] == final["max_event"] > before["cursor"]


def test_restart_split_batch_dies_between_the_two_wakes(tmp_path, monkeypatch):
    before, crashed, final = _restart_case(tmp_path, monkeypatch, "between_wakes", kinds=MIXED, split=True)
    assert crashed["cursor"] == before["cursor"]
    assert [_label(r) for r in _wake_rows(crashed)] == ["d"], "the 2nd admission died before its commit"
    rows = _wake_rows(final)
    for label in ("d", "r"):
        done = [r for r in rows if _label(r) == label and r["outcome"] == "completed"]
        assert len(done) == 1, (label, rows)
    texts = {_label(r): r["text"] for r in rows if r["outcome"] == "completed"}
    assert _status_word("blocked") in texts["d"]
    assert _status_word("completed") in texts["r"] and _status_word("changes_requested") in texts["r"]
    assert "missing README line" in texts["r"] and "approved by reviewer" in texts["r"]
    assert final["cursor"] == final["max_event"]


# ---------------------------------------------------------------------------- in-process tests

@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(home / "kanban.db"))
    for name in ("HERMES_DELEGATED_CHILD", "HERMES_SINGLE_QUERY_SESSION", "HERMES_KANBAN_HOME"):
        monkeypatch.delenv(name, raising=False)
    return home


async def _leader(home, kinds, gate=None, fail=None):
    runner, authority, db = await _boot(home, "owner", _handler(home, gate=gate, fail=fail))
    live = _create_leader_session(authority)
    tid = _subscribe(live, kinds)
    (Path(home) / "ids.json").write_text(json.dumps({"tid": tid, "sid": live.source.chat_id}))
    return runner, authority, db, tid


def test_local_adapter_is_bound_to_its_runner():
    from types import SimpleNamespace
    from gateway.session_local import LocalSessionAdapter
    runner = object()
    assert LocalSessionAdapter(SimpleNamespace(runner=runner, sessions={})).gateway_runner is runner


@pytest.mark.parametrize("kind", ["completed", "changes_requested"])
def test_cursor_waits_for_the_wake_turn_to_complete(home, kind):
    async def run():
        gate = asyncio.Event()
        runner, _authority, db, tid = await _leader(home, (kind,), gate=gate)
        try:
            before = _state(home)
            await _tick(runner)
            await async_wait_until(lambda: [r["status"] for r in _wake_rows(_state(home))] == ["started"],
                                   what="the wake turn to start")
            mid = _state(home)
            assert [(r["status"], r["outcome"]) for r in _wake_rows(mid)] == [("started", None)]
            assert mid["cursor"] == before["cursor"], "admitted is not handled: the cursor waits"
            await _tick(runner)  # still in flight: nothing new is admitted
            assert len(_wake_rows(_state(home))) == 1
            gate.set()
            await _settle(db)
            await _ticks(runner, db, 2)
            final = _state(home)
            rows = _wake_rows(final)
            assert [(r["status"], r["outcome"]) for r in rows] == [("terminal", "completed")]
            assert tid in rows[0]["text"] and _status_word(kind) in rows[0]["text"]
            if kind == "changes_requested":
                assert "missing README line" in rows[0]["text"]
            assert final["cursor"] == final["max_event"] > before["cursor"]
        finally:
            db.close()
    asyncio.run(run())


def test_refusals_keep_cursor_subscription_and_counter_on_one_runner(home):
    async def run():
        from persistence.core.errors import AuthorityRefusal as RuntimeStoreError
        runner, authority, db, _tid = await _leader(home, ("completed",))
        try:
            before = _state(home)
            real = authority.admit_automation

            async def refuse(*args, **kwargs):
                raise RuntimeStoreError("queue_full")
            authority.admit_automation = refuse
            for _ in range(14):  # past MAX_SEND_FAILURES (12), same runner, same counter dict
                await _tick(runner)
            refused = _state(home)
            assert refused["subscribed"] and refused["cursor"] == before["cursor"]
            assert _wake_rows(refused) == []
            assert not any(runner._kanban_sub_fail_counts.values()), runner._kanban_sub_fail_counts
            authority.admit_automation = real
            await _ticks(runner, db, 3)
            final = _state(home)
            assert [(r["status"], r["outcome"]) for r in _wake_rows(final)] == [("terminal", "completed")]
            assert final["cursor"] == final["max_event"]
        finally:
            db.close()
    asyncio.run(run())


@pytest.mark.parametrize("split", [False, True], ids=["one-wake", "two-wakes"])
def test_mixed_batch_contents(home, monkeypatch, split):
    if split:
        import gateway.warning_notifications as wn
        monkeypatch.setattr(wn, "warning_notifications_enabled", lambda *a, **k: False)

    async def run():
        runner, _authority, db, tid = await _leader(home, MIXED)
        try:
            await _ticks(runner, db, 3)
            final = _state(home)
            rows = _wake_rows(final)
            assert all(r["outcome"] == "completed" for r in rows)
            words = {k: _status_word(k) for k in MIXED}
            if not split:
                assert [_label(r) for r in rows] == ["a"]
                text = rows[0]["text"]
                assert tid in text and all(w in text for w in words.values())
                assert "missing README line" in text and "approved by reviewer" in text
            else:
                by = {_label(r): r["text"] for r in rows}
                assert sorted(by) == ["d", "r"]
                assert words["blocked"] in by["d"] and words["completed"] not in by["d"]
                assert words["completed"] in by["r"] and words["changes_requested"] in by["r"]
                assert words["blocked"] not in by["r"]
                assert "missing README line" in by["r"] and "approved by reviewer" in by["r"]
            assert final["cursor"] == final["max_event"]
        finally:
            db.close()
    asyncio.run(run())


def test_attempt_cap_holds_the_batch_without_losing_it(home):
    """Turns that keep failing: 3 attempts, then the batch is held (no wake storm) with the cursor
    unmoved; a later event on the card opens a new batch, which carries the held events too."""
    failing = {"on": True}

    async def run():
        runner, _authority, db, tid = await _leader(home, ("changes_requested",), fail=lambda: failing["on"])
        try:
            before = _state(home)
            await _ticks(runner, db, 6)
            held = _state(home)
            assert [r["outcome"] for r in _wake_rows(held)] == ["failed"] * 3, _wake_rows(held)
            assert held["cursor"] == before["cursor"]
            failing["on"] = False
            _append_events(tid, ("completed",))
            await _ticks(runner, db, 3)
            final = _state(home)
            last = _wake_rows(final)[-1]
            assert last["outcome"] == "completed"
            assert _status_word("changes_requested") in last["text"] and _status_word("completed") in last["text"]
            assert final["cursor"] == final["max_event"]
        finally:
            db.close()
    asyncio.run(run())


# ---------------------------------------------------------------------------- archive removal

def _events(tid):
    """``(id, kind)`` of the card's events the notifier reads (TERMINAL_KINDS)."""
    from gateway.kanban_watchers_notifier import TERMINAL_KINDS
    from hermes_cli import kanban_db_connect as kbc
    conn = kbc.connect()
    try:
        return [(int(r[0]), r[1]) for r in conn.execute(
            "SELECT id, kind FROM task_events WHERE task_id = ? ORDER BY id", (tid,)) if r[1] in TERMINAL_KINDS]
    finally:
        conn.close()


def _set_cursor(tid, value):
    """A competing writer (another consumer of the same row) moves the cursor."""
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn
    conn = kbc.connect()
    try:
        sub = kbn.list_notify_subs(conn, task_id=tid)[0]
        kbn.advance_notify_cursor(conn, task_id=tid, platform=sub["platform"], chat_id=sub["chat_id"],
                                  thread_id=sub.get("thread_id") or "", new_cursor=value)
    finally:
        conn.close()


def _record_cas(runner, before_cas=None):
    """Record what the runner's CAS wrapper (``_kanban_rewind``) returns; ``before_cas`` runs a
    competing write right before each forward CAS (``advance_from_read``)."""
    results = []
    real = runner._kanban_rewind

    def cas(sub, expected, new, board=None):
        if before_cas is not None and new > expected:
            before_cas()
        out = real(sub, expected, new, board)
        results.append(((expected, new), out))
        return out
    runner._kanban_rewind = cas
    return results


async def _reviewer_case(home):
    """An older batch is confirmed while newer events wait: cursor 1; the admission of the batch up to 2 completed and
    the cursor was not moved yet; then 3=completed and 4=archived arrive."""
    runner, authority, db, tid = await _leader(home, ("changes_requested",))
    await _tick(runner)
    await _settle(db)
    mid = _state(home)
    assert [(r["status"], r["outcome"]) for r in _wake_rows(mid)] == [("terminal", "completed")]
    _append_events(tid, ("completed", "archived"))
    c0 = mid["cursor"]
    assert c0 == 1 and _events(tid) == [(2, "changes_requested"), (3, "completed"), (4, "archived")]
    return runner, authority, db, tid, c0


def test_archive_partial_confirmation_keeps_the_subscription(home):
    """Confirming the older batch (up to 2) is a PARTIAL confirmation: the cursor moves to 2, the
    subscription stays; the new batch (3, 4) is woken, completes, and only then the cursor reaches the
    archive event and the subscription goes."""
    async def run():
        runner, _authority, db, _tid, c0 = await _reviewer_case(home)
        try:
            cas = _record_cas(runner)
            await _tick(runner)
            partial = _state(home)
            assert partial["subscribed"], "the subscription went with events 3..4 unconsumed"
            assert partial["cursor"] == c0 + 1 and cas == [((c0, c0 + 1), True)]
            await _settle(db)
            await _ticks(runner, db, 3)
            final = _state(home)
            rows = _wake_rows(final)
            assert [(r["status"], r["outcome"]) for r in rows] == [("terminal", "completed")] * 2
            assert _status_word("completed") in rows[1]["text"] and "approved by reviewer" in rows[1]["text"]
            assert [t["phase"] for t in final["turns"]] == ["completed", "completed"]
            assert ((c0 + 1, c0 + 3), True) in cas
            assert not final["subscribed"], "consumed up to the archive event: the subscription goes"
        finally:
            db.close()
    asyncio.run(run())


@pytest.mark.parametrize("competitor", ["below_archive", "at_archive"])
def test_archive_lost_cas_decides_from_the_cursor_read_back(home, competitor):
    """The forward CAS loses to a competing writer. The wrapper returns False (no longer dropped) and
    the removal follows the cursor read back: below the archive event the subscription stays and the
    next tick consumes the rest; at the archive event it goes."""
    async def run():
        runner, _authority, db, tid = await _leader(home, ("completed", "archived"))
        try:
            before = _state(home)
            c0 = before["cursor"]
            assert _events(tid) == [(c0 + 1, "completed"), (c0 + 2, "archived")]
            await _tick(runner)  # admits the wake for the batch up to the archive event
            await _settle(db)
            target = c0 + 1 if competitor == "below_archive" else c0 + 2
            cas = _record_cas(runner, before_cas=lambda: _set_cursor(tid, target))
            await _tick(runner)  # every group ok -> CAS c0 -> c0+2, lost to the competitor
            lost = _state(home)
            assert cas == [((c0, c0 + 2), False)], cas
            if competitor == "below_archive":
                assert lost["subscribed"] and lost["cursor"] == c0 + 1
                del runner._kanban_rewind  # the competitor is gone
                await _ticks(runner, db, 2)  # reads the archived event alone (no wake kind) and settles it
            final = _state(home)
            assert not final["subscribed"]
            assert [(r["status"], r["outcome"]) for r in _wake_rows(final)] == [("terminal", "completed")]
            assert [t["phase"] for t in final["turns"]] == ["completed"]
        finally:
            db.close()
    asyncio.run(run())


# ---------------------------------------------------------------------------- claim durability (single process)

def _claim_like_the_notifier(tmp_path, monkeypatch, platform):
    """One notifier collection of a subscription on ``platform``; returns ``(tid, cursor before, deliveries)``."""
    from types import SimpleNamespace
    from gateway import kanban_watchers_notifier as notifier
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "kanban.db"))
    conn = kanban_db_connect.connect()
    try:
        tid = kanban_db.create_task(conn, title="probe", assignee="worker")
        kanban_db_notify.add_notify_sub(conn, task_id=tid, platform=platform, chat_id="chat-1",
                                        delivery_mode="notify+wake")
        kanban_db.complete_task(conn, tid, summary="done")
        before = kanban_db_notify.list_notify_subs(conn, task_id=tid)[0]["last_event_id"]
    finally:
        conn.close()
    monkeypatch.setattr(notifier, "_adapter_for_subscription", lambda *a, **k: object())
    runner = SimpleNamespace(adapters={}, _owns_kanban_dispatcher_lock=lambda: True)
    collector = notifier._Collector(runner, kanban_db, notifier_profile=None, gc_due=False, gc_retention_days=30)
    collector.active_platforms = {platform}
    conn = kanban_db_connect.connect()
    try:
        for sub in kanban_db_notify.list_notify_subs(conn, task_id=tid):
            claimed = collector._claim_for_sub(conn, "default", sub)
            if claimed is not None:
                collector.deliveries.append(claimed)
    finally:
        conn.close()
    return tid, before, collector.deliveries


def _cursor_and_unseen(tid, platform):
    """What a fresh process sees after the claiming process died without a rewind."""
    from gateway.kanban_watchers_notifier import TERMINAL_KINDS
    conn = kanban_db_connect.connect()
    try:
        cursor = kanban_db_notify.list_notify_subs(conn, task_id=tid)[0]["last_event_id"]
        _, events = kanban_db_notify.unseen_events_for_sub(
            conn, task_id=tid, platform=platform, chat_id="chat-1", kinds=TERMINAL_KINDS)
        return cursor, [ev.kind for ev in events]
    finally:
        conn.close()


def test_local_wake_cursor_stays_put_until_the_wake_settles(tmp_path, monkeypatch):
    """Process death between the notifier's claim and the wake's completion: the event is still unseen."""
    tid, before, deliveries = _claim_like_the_notifier(tmp_path, monkeypatch, "local")
    assert [d["cursor"] > d["old_cursor"] for d in deliveries] == [True]
    cursor, unseen = _cursor_and_unseen(tid, "local")  # no rewind, no advance: the process is gone
    assert cursor == before
    assert unseen == ["completed"]


def test_other_platforms_keep_the_claim_before_delivery_contract(tmp_path, monkeypatch):
    tid, before, deliveries = _claim_like_the_notifier(tmp_path, monkeypatch, "telegram")
    assert [d["cursor"] > d["old_cursor"] for d in deliveries] == [True]
    cursor, unseen = _cursor_and_unseen(tid, "telegram")
    assert cursor == deliveries[0]["cursor"] > before
    assert unseen == []


# ---------------------------------------------------------------------------- retained subscriptions and the stale-subscription GC

def _comments(tid):
    from hermes_cli import kanban_db_connect as kbc
    conn = kbc.connect()
    try:
        return [(r[0], r[1]) for r in conn.execute(
            "SELECT author, body FROM task_comments WHERE task_id = ? ORDER BY id", (tid,))]
    finally:
        conn.close()


def _tid(tmp_path):
    return json.loads((tmp_path / "home" / "ids.json").read_text())["tid"]


@pytest.mark.parametrize("path", ["wake", "ping"])
def test_restart_after_12_failures_keeps_the_local_subscription(tmp_path, monkeypatch, path):
    """14 consecutive failures (wake leg: an infrastructure exception from the LOCAL wake path;
    ping leg: the local adapter's send raising) in one life, then the process dies. The LOCAL
    subscription and its cursor are kept, with a diagnostic on the card; the next life delivers."""
    before, crashed, final = _restart_case(tmp_path, monkeypatch, f"errors_{path}")
    tid = _tid(tmp_path)
    assert crashed["subscribed"], "the LOCAL subscription was dropped after the failures"
    assert crashed["cursor"] == before["cursor"] and _wake_rows(crashed) == []
    notes = [body for author, body in _comments(tid) if author == "kanban-notifier"]
    assert len(notes) == 1 and "retained" in notes[0] and "injected" in notes[0], notes
    rows = _wake_rows(final)
    assert [(r["status"], r["outcome"]) for r in rows] == [("terminal", "completed")]
    assert tid in rows[0]["text"] and "approved by reviewer" in rows[0]["text"]
    assert [t["phase"] for t in final["turns"]] == ["completed"]
    assert final["cursor"] == _events(tid)[-1][0] > before["cursor"]


def _age_card(tid, days):
    """The card and every one of its events become ``days`` old (the stale-subscription GC's clock)."""
    import time
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    old = int(time.time()) - days * 86400
    conn = kbc.connect()
    try:
        with kb.write_txn(conn):
            conn.execute("UPDATE task_events SET created_at = ? WHERE task_id = ?", (old, tid))
            conn.execute("UPDATE tasks SET created_at = ?, completed_at = ? WHERE id = ?", (old, old, tid))
        return conn.execute("SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()[0]
    finally:
        conn.close()


def test_restart_gc_spares_unconsumed_events_31_days_old(tmp_path, monkeypatch):
    """the card sat ``done`` for 31 days with its ``completed`` event still unconsumed (the
    gateway was down). The next life's first tick runs the stale-subscription GC (``gc_due`` on the
    first tick) before collecting: the GC spares the LOCAL row, the tick delivers, and the row is reaped
    only after the cursor confirmed the event."""
    home = tmp_path / "home"
    home.mkdir()
    setup = _life(home, "setup", "completed")
    assert setup.returncode == 0, setup.stderr[-4000:]
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(home / "kanban.db"))
    tid = _tid(tmp_path)
    assert _age_card(tid, 31) == "done"
    before = _state(home)
    assert before["subscribed"] and before["cursor"] < _events(tid)[-1][0]
    second = _life(home, "run", "none")  # every tick of this life runs the GC (gc_due) first
    assert second.returncode == 0, second.stderr[-4000:]
    final = _state(home)
    rows = _wake_rows(final)
    assert [(r["status"], r["outcome"]) for r in rows] == [("terminal", "completed")], \
        "the GC removed the subscription before its events were delivered"
    assert [t["phase"] for t in final["turns"]] == ["completed"]
    assert not final["subscribed"], "once confirmed, the stale row is still reaped by the same GC"


@pytest.mark.parametrize("crash", ["before_cas", "after_cas"])
def test_restart_archive_removal_windows(tmp_path, monkeypatch, crash):
    """The gateway dies after the wake ``completed`` and before the CAS, or after the CAS and
    before the removal. A fresh process follows. No admission is repeated, the leader ran one turn, and the row either goes
    in the next life or stays inert at the archive event."""
    before, crashed, final = _restart_case(tmp_path, monkeypatch, crash, kinds=("completed", "archived"))
    top = _events(_tid(tmp_path))[-1]
    assert top[1] == "archived"
    assert [(r["status"], r["outcome"]) for r in _wake_rows(crashed)] == [("terminal", "completed")]
    assert crashed["subscribed"], "the row is still there after the death (the DELETE rolled back)"
    assert crashed["cursor"] == (before["cursor"] if crash == "before_cas" else top[0])
    assert [(r["status"], r["outcome"]) for r in _wake_rows(final)] == [("terminal", "completed")]
    assert [t["phase"] for t in final["turns"]] == ["completed"]
    if crash == "before_cas":
        assert not final["subscribed"], "the next life confirms, moves the cursor and removes the row"
    else:
        assert final["subscribed"] and final["cursor"] == top[0], "inert row, every event consumed"


if __name__ == "__main__":
    _phase, *_rest, _home = sys.argv[1:]
    _env(_home)
    if _phase == "setup":
        asyncio.run(_life_setup(_home, tuple(_rest[0].split(","))))
    elif _phase == "run":
        asyncio.run(_life_run(_home, _rest[0]))
    sys.exit(0)
