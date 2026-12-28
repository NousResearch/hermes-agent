"""A completion whose owner process died is re-offered by processes that are ALREADY running (#97202).

Startup replay (``restore_undelivered_completions``) runs once per process, so before this a result
persisted by a process that then died (a desktop reload) waited for the next process start. These
tests produce the orphan with a real owner process against a real temp ``state.db``; time is injected
(``now=``) or written into the row, never raced against the wall clock.
"""

import json
import logging
import os
import queue
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
from agent.subagents import background as ad
from tests.waiting import wait_until
from terminal_backends.process_registry import process_registry
from agent.completion_notices.awaiting import release, take_ready

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# The owner dispatches, its child fails (the reload-interrupted child of the report lands as
# state='error'), the completion is persisted, and the process dies before anything delivers it.
_OWNER = r'''
import os, time
from agent.subagents import background as ad
def child():
    raise RuntimeError("interrupted: waiting for model response")
r = ad.dispatch_async_delegation(
    goal="adversarial review", context=None, toolsets=None, role="leaf", model="m",
    session_key="bot-chat", parent_session_id="bot-parent", runner=child)
deadline = time.time() + 10
while ad.active_count() and time.time() < deadline:
    time.sleep(.01)
print(r["delegation_id"], flush=True)
os._exit(0)
'''


@pytest.fixture(autouse=True)
def _clean_state():
    ad._reset_for_tests()
    yield
    ad._reset_for_tests()


def _orphan(home: Path) -> str:
    """Run a real owner process under ``home`` and return the id of the completion it left pending."""
    home.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HERMES_HOME": str(home), "PYTHONPATH": REPO}
    out = subprocess.run([sys.executable, "-c", _OWNER], cwd=REPO, env=env, text=True,
                         capture_output=True, timeout=60, check=True)
    return out.stdout.strip().splitlines()[-1]


def _row(home: Path, delegation_id: str) -> dict:
    conn = sqlite3.connect(home / "state.db")
    try:
        conn.row_factory = sqlite3.Row
        return dict(conn.execute("SELECT * FROM async_delegations WHERE delegation_id=?", (delegation_id,)).fetchone())
    finally:
        conn.close()


def _set(home: Path, delegation_id: str, **cols) -> None:
    conn = sqlite3.connect(home / "state.db")
    try:
        conn.execute(f"UPDATE async_delegations SET {', '.join(f'{k}=?' for k in cols)} WHERE delegation_id=?",
                     (*cols.values(), delegation_id))
        conn.commit()
    finally:
        conn.close()


class _Home:
    """Bind the profile home for code outside a turn, the way a delivery loop does."""

    def __init__(self, home: Path):
        self.home = home

    def __enter__(self):
        self._token = set_hermes_home_override(str(self.home))
        return self

    def __exit__(self, *exc):
        reset_hermes_home_override(self._token)


def _drain(q) -> list:
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


def test_orphaned_terminal_completion_is_offered_once_while_the_process_runs(tmp_path):
    home = tmp_path / "home"
    delegation_id = _orphan(home)
    row = _row(home, delegation_id)
    assert (row["state"], row["delivery_state"]) == ("error", "pending") and row["event_json"]
    q = queue.Queue()
    with _Home(home):
        # Freshly written: a live consumer may still be on it, so the sweep leaves it alone.
        assert ad.sweep_orphaned_completions(q, now=row["updated_at"] + 1) == 0
        later = row["updated_at"] + ad._ORPHAN_STALE_S + 1
        assert ad.sweep_orphaned_completions(q, now=later) == 1
        (evt,) = _drain(q)
        assert evt["delegation_id"] == delegation_id and evt["status"] == "error"
        assert evt["session_key"] == "bot-chat" and evt["restored"] is True
        # Offered once per process: the next sweep does not flood the queue with the same row.
        assert ad.sweep_orphaned_completions(q, now=later + 60) == 0
        assert q.empty()
        # Delivery still goes through the atomic claim: a second consumer (another process that
        # also offered the row) cannot claim it, and the winner's ack settles the row.
        claim = ad.claim_event_delivery(evt, "first")
        assert claim
        assert ad.claim_event_delivery(evt, "second") is None
        assert ad.complete_completion_delivery(delegation_id, claim)
    assert _row(home, delegation_id)["delivery_state"] == "delivered"


def test_row_owned_by_a_live_process_is_never_swept(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    q = queue.Queue()
    with _Home(home):
        handle = ad.dispatch_async_delegation(
            goal="mine", context=None, toolsets=None, role="leaf", model="m", session_key="live",
            runner=lambda: {"status": "completed", "summary": "done"})
        deadline = time.monotonic() + 10
        while ad.active_count() and time.monotonic() < deadline:
            time.sleep(0.01)
        row = _row(home, handle["delegation_id"])
        assert row["owner_pid"] == os.getpid() and row["delivery_state"] == "pending"
        assert ad.sweep_orphaned_completions(q, now=row["updated_at"] + 3600) == 0
    assert q.empty()


def test_live_owner_row_whose_queue_copy_was_lost_is_re_offered_after_a_lease(tmp_path, monkeypatch, caplog):
    """The owner is alive but its one in-memory copy never reaches a drained queue (#140718, #144563):
    the ledger re-offers it once nobody touched the row for a claim lease, never while a copy is queued
    or held off-queue by a poller, never for another live process's row (its queue is out of sight),
    and a copy handed back again waits out the re-offer's own lease; only the first re-offer warns."""
    home = tmp_path / "home"
    home.mkdir()
    q, lost_q = queue.Queue(), queue.Queue()
    monkeypatch.setattr(process_registry, "completion_queue", lost_q)  # nobody drains this one
    with _Home(home):
        handle = ad.dispatch_async_delegation(
            goal="mine", context=None, toolsets=None, role="leaf", model="m", session_key="live",
            runner=lambda: {"status": "completed", "summary": "done"})
        wait_until(lambda: ad.active_count() == 0, timeout=10, what="delegation finished")
        delegation_id = handle["delegation_id"]
        row = _row(home, delegation_id)
        assert row["owner_pid"] == os.getpid() and row["delivery_state"] == "pending"
        monkeypatch.setattr(process_registry, "completion_queue", q)
        lease = row["updated_at"] + ad._CLAIM_LEASE_S + 1
        # A consumer may still hold the copy off-queue: leave it for a whole lease.
        assert ad.sweep_orphaned_completions(q, now=row["updated_at"] + ad._ORPHAN_STALE_S + 1) == 0
        held = take_ready(lost_q, 0)  # another session's poller is still routing the copy
        assert ad.sweep_orphaned_completions(q, now=lease) == 0
        release(held)  # ...and dropped it: the copy is gone
        caplog.set_level(logging.DEBUG, logger="agent.subagents.background")
        assert ad.sweep_orphaned_completions(q, now=lease) == 1
        assert ad.sweep_orphaned_completions(q, now=lease + 60) == 0  # the re-offered copy is queued
        (evt,) = _drain(q)
        ad.return_completion_offer(evt)  # dropped and handed back again
        assert ad.sweep_orphaned_completions(q, now=lease + 90) == 0  # within the re-offer's own lease
        assert ad.sweep_orphaned_completions(q, now=lease + ad._CLAIM_LEASE_S + 1) == 1
        assert [r.levelno for r in caplog.records if "Re-offering" in r.getMessage()] == [logging.WARNING,
                                                                                          logging.DEBUG]
        (evt,) = _drain(q)
        assert evt["delegation_id"] == delegation_id and evt["summary"] == "done"
        claim = ad.claim_event_delivery(evt, "first")
        assert claim and ad.claim_event_delivery(evt, "second") is None
        assert ad.complete_completion_delivery(delegation_id, claim)
        # Another live process's row: its copy lives in that process's queue.
        other = ad.dispatch_async_delegation(
            goal="theirs", context=None, toolsets=None, role="leaf", model="m", session_key="live",
            runner=lambda: {"status": "completed", "summary": "done"})
        wait_until(lambda: ad.active_count() == 0, timeout=10, what="delegation finished")
        _drain(q)
        _set(home, other["delegation_id"], owner_pid=os.getppid(), owner_started_at=None)
        assert ad.sweep_orphaned_completions(q, now=time.time() + 3600) == 0
    assert q.empty()
    assert _row(home, delegation_id)["delivery_state"] == "delivered"


def test_offered_copy_lost_without_hand_back_is_re_offered_after_a_lease(tmp_path):
    """A replayed copy discarded without ``return_completion_offer`` no longer pins the row until the
    next restart: once it is off every queue for a lease, the sweep offers the row again."""
    home = tmp_path / "home"
    delegation_id = _orphan(home)
    row = _row(home, delegation_id)
    q = queue.Queue()
    with _Home(home):
        assert ad.restore_undelivered_completions(q) == 1
        _drain(q)  # discarded without handing the offer back
        assert ad.sweep_orphaned_completions(q, now=row["updated_at"] + ad._ORPHAN_STALE_S + 1) == 0
        assert ad.sweep_orphaned_completions(q, now=row["updated_at"] + ad._CLAIM_LEASE_S + 1) == 1
    assert [e["delegation_id"] for e in _drain(q)] == [delegation_id]


def test_sweep_is_bound_to_the_profile_home_it_runs_under(tmp_path):
    """A→B→A: each profile's sweep reads only its own ledger and never adopts the other's row."""
    home_a, home_b = tmp_path / "a", tmp_path / "b"
    id_a, id_b = _orphan(home_a), _orphan(home_b)
    later = max(_row(home_a, id_a)["updated_at"], _row(home_b, id_b)["updated_at"]) + ad._ORPHAN_STALE_S + 1
    q = queue.Queue()
    with _Home(home_a):
        ad.sweep_orphaned_completions(q, now=later)
    assert [e["delegation_id"] for e in _drain(q)] == [id_a]
    with _Home(home_b):
        ad.sweep_orphaned_completions(q, now=later)
    assert [e["delegation_id"] for e in _drain(q)] == [id_b]
    with _Home(home_a):
        assert ad.sweep_orphaned_completions(q, now=later + 60) == 0
    assert q.empty()
    assert _row(home_b, id_b)["delivery_state"] == "pending"


def test_restart_replay_and_sweep_never_offer_the_same_row_twice(tmp_path):
    home = tmp_path / "home"
    delegation_id = _orphan(home)
    later = _row(home, delegation_id)["updated_at"] + ad._ORPHAN_STALE_S + 1
    q = queue.Queue()
    with _Home(home):
        assert ad.restore_undelivered_completions(q) == 1
        assert ad.sweep_orphaned_completions(q, now=later) == 0
    assert [e["delegation_id"] for e in _drain(q)] == [delegation_id]


@pytest.mark.parametrize("exhausted", ["attempts", "age"])
def test_orphan_past_its_delivery_budget_converges_to_dropped(tmp_path, exhausted):
    home = tmp_path / "home"
    delegation_id = _orphan(home)
    row = _row(home, delegation_id)
    later = row["updated_at"] + ad._ORPHAN_STALE_S + 1
    if exhausted == "attempts":
        _set(home, delegation_id, delivery_attempts=ad._MAX_DELIVERY_ATTEMPTS)
    else:
        later = row["completed_at"] + ad._MAX_COMPLETION_REPLAY_AGE_S + 1
    q = queue.Queue()
    with _Home(home):
        assert ad.sweep_orphaned_completions(q, now=later) == 0
    assert q.empty()
    assert _row(home, delegation_id)["delivery_state"] == "dropped"


def test_in_flight_claim_is_left_to_its_holder(tmp_path):
    home = tmp_path / "home"
    delegation_id = _orphan(home)
    row = _row(home, delegation_id)
    later = row["updated_at"] + ad._ORPHAN_STALE_S + 1
    _set(home, delegation_id, delivery_claim="other-process", delivery_claimed_at=later - 1)
    q = queue.Queue()
    with _Home(home):
        assert ad.sweep_orphaned_completions(q, now=later) == 0
    assert q.empty()


def test_gateway_watcher_sweeps_each_served_ledger_in_its_own_scope(tmp_path, monkeypatch):
    """The gateway's delivery loop re-offers a secondary profile's orphan while it runs."""
    from gateway.run import GatewayRunner

    home_b = tmp_path / "b"
    delegation_id = _orphan(home_b)
    stale = time.time() - ad._ORPHAN_STALE_S - 60
    _set(home_b, delegation_id, updated_at=stale, completed_at=stale)
    isolated = queue.Queue()
    monkeypatch.setattr(process_registry, "completion_queue", isolated)
    runner = object.__new__(GatewayRunner)
    runner._primary_profile_name = "default"
    runner._served_profile_homes = {"default": get_hermes_home(), "b": home_b}
    runner._sweep_orphaned_completion_ledgers()
    assert [e["delegation_id"] for e in _drain(isolated)] == [delegation_id]


def test_tui_notification_poller_sweeps_under_its_session_profile(tmp_path, monkeypatch):
    """The desktop/TUI delivery loop runs the (throttled) sweep in the session's own profile scope."""
    from tui_gateway import server

    home_b = tmp_path / "b"
    home_b.mkdir()
    stop = threading.Event()
    seen = []

    def fake_sweep(target_queue):
        seen.append((str(get_hermes_home()), target_queue))
        stop.set()
        return 0

    monkeypatch.setattr(ad, "maybe_sweep_orphaned_completions", fake_sweep)
    isolated = queue.Queue()
    monkeypatch.setattr(process_registry, "completion_queue", isolated)
    session = {"profile_home": str(home_b), "_finalized": False}
    server._notification_poller_loop(stop, "sid-orphan-sweep", session)
    assert seen and seen[0][0] == str(home_b) and seen[0][1] is isolated


def _tui_session(session_key: str, home: Path) -> dict:
    return {"history_lock": threading.RLock(), "running": False, "history": [], "session_key": session_key,
            "profile_home": str(home), "_finalized": False, "_notification_emitted": set()}


def test_offer_dropped_by_a_session_that_cannot_own_it_is_re_offered_to_the_owner(tmp_path, monkeypatch):
    """Every TUI/Desktop poller drains one process-wide queue. A session that cannot prove it owns an
    async delegation drops its copy while the durable row stays pending, so the offer must not
    suppress the next sweep: the owning session, live later, still gets the row without a restart."""
    from agent.completion_notices.rendering import format_process_notification
    from tui_gateway import server

    home = tmp_path / "home"
    delegation_id = _orphan(home)
    later = _row(home, delegation_id)["updated_at"] + ad._ORPHAN_STALE_S + 1
    q = queue.Queue()
    registry = type("Registry", (), {"completion_queue": q, "completion_routing_lock": threading.RLock(),
                                     "is_completion_consumed": lambda self, sid: False})()
    started = []
    monkeypatch.setattr(server, "_emit", lambda *a, **k: None)
    monkeypatch.setattr(server, "_run_prompt_submit",
                        lambda rid, sid, session, text, **kw: (started.append(sid), True)[1])  # accepted turn

    def drain(sid, session):
        ready, actions = server._notif_drain_ready(sid, session, registry)
        server._notif_handle_ready(sid, session, ready, session["_notification_emitted"], registry,
                                   format_process_notification, None, reservations=actions)

    other, owner = _tui_session("other-chat", home), _tui_session("bot-chat", home)
    with _Home(home):
        monkeypatch.setitem(server._sessions, "sid-other", other)
        assert ad.sweep_orphaned_completions(q, now=later) == 1
        drain("sid-other", other)  # the wrong session wins the dequeue while the owner is not live yet
        assert q.empty() and started == []
        assert _row(home, delegation_id)["delivery_state"] == "pending"

        monkeypatch.setitem(server._sessions, "sid-owner", owner)  # the owner resumes
        assert ad.sweep_orphaned_completions(q, now=later + ad.ORPHAN_SWEEP_INTERVAL_S) == 1
        drain("sid-owner", owner)
    assert started == ["sid-owner"]
    assert _row(home, delegation_id)["delivery_state"] == "delivered"
    with _Home(home):  # delivered rows are never offered again
        assert ad.sweep_orphaned_completions(q, now=later + 2 * ad.ORPHAN_SWEEP_INTERVAL_S) == 0


def test_offer_released_after_a_failed_tui_turn_is_re_offered(tmp_path, monkeypatch):
    """The TUI poller releases its claim and discards its copy when the turn cannot start; the row is
    pending again with one attempt spent, so the sweep offers it again instead of skipping it."""
    from agent.completion_notices.rendering import format_process_notification
    from tui_gateway import server

    home = tmp_path / "home"
    delegation_id = _orphan(home)
    later = _row(home, delegation_id)["updated_at"] + ad._ORPHAN_STALE_S + 1
    q = queue.Queue()
    monkeypatch.setattr(process_registry, "completion_queue", q)
    registry = process_registry
    monkeypatch.setattr(server, "_emit", lambda *a, **k: None)
    monkeypatch.setattr(server, "_run_prompt_submit",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no free worker")))
    owner = _tui_session("bot-chat", home)
    with _Home(home):
        monkeypatch.setitem(server._sessions, "sid-owner", owner)
        assert ad.sweep_orphaned_completions(q, now=later) == 1
        ready, actions = server._notif_drain_ready("sid-owner", owner, registry)
        server._notif_handle_ready("sid-owner", owner, ready, owner["_notification_emitted"],
                                   registry, format_process_notification, None, reservations=actions)
        row = _row(home, delegation_id)
        assert owner["running"] is False
        assert (row["delivery_state"], row["delivery_claim"], row["delivery_attempts"]) == ("pending", None, 1)
        assert [e["delegation_id"] for e in _drain(q)] == [delegation_id]
        assert ad.sweep_orphaned_completions(q, now=row["updated_at"] + ad._ORPHAN_STALE_S + 1) == 1
    assert [e["delegation_id"] for e in _drain(q)] == [delegation_id]


# ── An idle profile's sweep ─────────────────────────────────────────────────────────────────────────────────────
def _settle(home: Path) -> None:
    """Age the store's files past the same-tick window, as an idle profile's are."""
    old = time.time() - 60
    for path in home.glob("state.db*"):
        os.utime(path, (old, old))


@pytest.fixture
def opens(monkeypatch):
    """Every ledger handle the sweep opens: ``reader`` or ``writer``."""
    seen, reader, writer = [], ad._ledger_reader, ad._ledger
    monkeypatch.setattr(ad, "_ledger_reader", lambda: seen.append("reader") or reader())
    monkeypatch.setattr(ad, "_ledger", lambda *a: seen.append("writer") or writer(*a))
    return seen


def _idle_home(tmp_path) -> Path:
    home = tmp_path / "home"
    home.mkdir(parents=True)
    with _Home(home), ad._ledger() as store:
        store.coordination.list_inflight_delegations()
    _settle(home)
    return home


def _insert_from_another_process(home: Path, delegation_id: str, **cols) -> None:
    """A finished row a process that has since died left behind, committed by a real other process."""
    row = {"delegation_id": delegation_id, "origin_session": "s", "state": "error", "dispatched_at": 1.0,
           "completed_at": time.time(), "updated_at": time.time(), "delivery_state": "pending", "owner_pid": 2 ** 22 + 7,
           "owner_started_at": 1, **cols}
    row.setdefault("event_json", json.dumps({"type": "async_delegation", "delegation_id": delegation_id}))
    code = ("import sqlite3, sys, json; c = sqlite3.connect(sys.argv[1]); r = json.loads(sys.argv[2]); "
            "c.execute(f\"INSERT INTO async_delegations ({', '.join(r)}) VALUES ({', '.join('?' * len(r))})\", "
            "tuple(r.values())); c.commit(); c.close()")
    subprocess.run([sys.executable, "-c", code, str(home / "state.db"), json.dumps(row)], check=True, timeout=60)


def test_an_idle_profile_is_swept_without_its_writer_and_then_without_opening_it(tmp_path, opens):
    home, q = _idle_home(tmp_path), queue.Queue()
    with _Home(home):
        opens.clear()
        assert ad.sweep_orphaned_completions(q) == 0
        assert opens == ["reader"]
        assert ad.sweep_orphaned_completions(q) == 0
        assert opens == ["reader"]


def test_a_row_another_process_writes_after_an_idle_sweep_is_still_offered(tmp_path, opens):
    home, q = _idle_home(tmp_path), queue.Queue()
    with _Home(home):
        assert ad.sweep_orphaned_completions(q) == ad.sweep_orphaned_completions(q) == 0
        _insert_from_another_process(home, "d-late")
        # Too fresh to offer now, and nothing will be written again before it is due: seeing it must not read as idle,
        # even once the files have settled.
        assert ad.sweep_orphaned_completions(q) == 0
        _settle(home)
        assert ad.sweep_orphaned_completions(q) == 0
        assert ad.sweep_orphaned_completions(q, now=time.time() + ad._ORPHAN_STALE_S + 1) == 1
        assert [evt["delegation_id"] for evt in _drain(q)] == ["d-late"]


@pytest.mark.parametrize("row", [
    {"state": "running", "completed_at": None, "event_json": None},
    {"delivery_claim": "tui:1:x", "delivery_claimed_at": 9e9},
], ids=["running", "claimed"])
def test_a_row_that_can_come_due_by_the_clock_alone_keeps_the_profile_from_reading_as_idle(tmp_path, opens, row):
    """A running unit whose owner dies, or a claim whose holder does, writes nothing more."""
    home, q = _idle_home(tmp_path), queue.Queue()
    row.setdefault("owner_pid", os.getpid())  # alive now
    _insert_from_another_process(home, "d-1", **{**row, "owner_started_at": None})
    _settle(home)
    with _Home(home):
        for _ in range(3):
            opens.clear()
            assert ad.sweep_orphaned_completions(q) == 0
            assert opens and not ad._nothing_owed_at


def test_a_store_written_in_the_last_moments_is_read_again(tmp_path, opens):
    """A second commit in the timestamp tick of the first moves no signature, so a fresh one is never trusted."""
    home, q = _idle_home(tmp_path), queue.Queue()
    with _Home(home):
        now = time.time()
        os.utime(home / "state.db", (now, now))
        ad.sweep_orphaned_completions(q)
        ad.sweep_orphaned_completions(q)
        assert opens.count("reader") == 2 and not ad._nothing_owed_at


def test_the_idle_answer_is_per_profile_and_expires(tmp_path, opens, monkeypatch):
    one, q = _idle_home(tmp_path / "one"), queue.Queue()
    two = _idle_home(tmp_path / "two")
    for home in (one, two):
        with _Home(home):
            ad.sweep_orphaned_completions(q)
    assert opens.count("reader") == 2
    clock = time.monotonic() + ad._NOTHING_OWED_MAX_AGE_S + 1
    monkeypatch.setattr(ad.time, "monotonic", lambda: clock)
    with _Home(one):
        ad.sweep_orphaned_completions(q)
    assert opens.count("reader") == 3


def _link(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")


def _linked_home(tmp_path) -> tuple[Path, Path]:
    """An idle home whose ``state.db`` is the operator's link to a store kept elsewhere under another name."""
    home, target = _idle_home(tmp_path), tmp_path / "disk" / "ledger.db"
    target.parent.mkdir()
    (home / "state.db").rename(target)
    _link(home / "state.db", target)
    return home, target


# Opens the store, then commits one finished row whose owner is dead, and keeps the store open until told to exit.
_OPEN_WRITER = r'''
import json, sqlite3, sys
c = sqlite3.connect(sys.argv[1])
assert c.execute("PRAGMA journal_mode").fetchone() == ("wal",)
c.execute("PRAGMA wal_autocheckpoint=0")
c.execute("SELECT count(*) FROM async_delegations").fetchone()
print("open", flush=True)
sys.stdin.readline()
event = json.dumps({"type": "async_delegation", "delegation_id": "d-linked"})
c.execute("INSERT INTO async_delegations (delegation_id, origin_session, state, dispatched_at, completed_at, updated_at,"
          " delivery_state, owner_pid, owner_started_at, event_json) VALUES ('d-linked', 's', 'error', 1, ?, ?,"
          " 'pending', ?, 1, ?)", (float(sys.argv[2]), float(sys.argv[2]), 2 ** 22 + 7, event))
c.commit()
print("committed", flush=True)
sys.stdin.readline()
'''


@pytest.mark.platforms("posix")  # SQLite itself follows a linked database only there
def test_a_row_an_open_writer_commits_to_a_linked_store_is_offered(tmp_path, opens):
    """The commit reaches only the WAL, which SQLite keeps beside the file the link leads to."""
    (home, target), q = _linked_home(tmp_path), queue.Queue()
    wal = target.with_name("ledger.db-wal")
    writer = subprocess.Popen([sys.executable, "-c", _OPEN_WRITER, str(home / "state.db"), str(time.time())],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert writer.stdout.readline() == "open\n"
        with _Home(home):
            assert ad.sweep_orphaned_completions(q) == ad.sweep_orphaned_completions(q) == 0
            assert opens.count("reader") == 1 and ad._nothing_owed_at  # the idle answer is in use
            before = target.stat()
            writer.stdin.write("\n")
            writer.stdin.flush()
            assert writer.stdout.readline() == "committed\n"
            after = target.stat()
            assert (after.st_mtime_ns, after.st_size) == (before.st_mtime_ns, before.st_size)
            assert wal.stat().st_size and not (home / "state.db-wal").exists()
            assert ad.sweep_orphaned_completions(q, now=time.time() + ad._ORPHAN_STALE_S + 1) == 1
        assert [evt["delegation_id"] for evt in _drain(q)] == ["d-linked"]
    finally:
        writer.communicate("\n", timeout=60)


def test_a_linked_store_is_known_by_the_files_it_leads_to(tmp_path):
    home, target = _linked_home(tmp_path)
    link, old = home / "state.db", time.time() - 60

    def put(path: Path, data: bytes) -> None:
        path.write_bytes(data)
        os.utime(path, (old, old))

    idle = ad._ledger_signature(link)
    assert idle is not None and idle == ad._ledger_signature(target)
    put(home / "state.db-wal", b"not this store's")
    assert ad._ledger_signature(link) == idle
    put(target.with_name("ledger.db-wal"), b"frames")
    assert ad._ledger_signature(link) not in (None, idle)
    other = tmp_path / "other.db"
    put(other, b"another store")
    link.unlink()
    _link(link, other)
    assert ad._ledger_signature(link) == ad._ledger_signature(other) != idle


@pytest.mark.parametrize("target", ["gone.db", "state.db"], ids=["broken", "loop"])
def test_a_link_that_leads_nowhere_sweeps_nothing(tmp_path, target):
    home = tmp_path / "home"
    home.mkdir()
    _link(home / "state.db", home / target)
    assert not any(ad._ledger_signature(home / "state.db") or ())
    with _Home(home):
        assert ad.sweep_orphaned_completions(queue.Queue()) == 0
    assert not ad._nothing_owed_at and not (home / "gone.db").exists()


def test_throttle_runs_at_most_one_sweep_per_home_per_interval(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ad, "sweep_orphaned_completions", lambda q, **kw: calls.append(str(get_hermes_home())) or 0)
    q = queue.Queue()
    with _Home(tmp_path / "a"):
        ad.maybe_sweep_orphaned_completions(q, now=100.0)
        ad.maybe_sweep_orphaned_completions(q, now=101.0)
        with _Home(tmp_path / "b"):  # another profile has its own clock
            ad.maybe_sweep_orphaned_completions(q, now=101.0)
        ad.maybe_sweep_orphaned_completions(q, now=100.0 + ad.ORPHAN_SWEEP_INTERVAL_S + 1)
    assert calls == [str(tmp_path / "a"), str(tmp_path / "b"), str(tmp_path / "a")]
