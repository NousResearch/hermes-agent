"""A notification its owner cannot take yet waits in the shared queue without costing the other pollers (#174469).

Every live session's poller drains one process-wide queue. Each used to take a foreign event, open its profile store
to judge it, put it back and retry 100 ms later. Real poller threads and real profile stores run here.
"""

from __future__ import annotations

import collections
import contextlib
import sqlite3
import threading

import pytest

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import close_all_stores, open_persistence, profile_scope
from terminal_backends.process_registry import process_registry
from tests.waiting import wait_until
from tui_gateway import notification_park, server


@pytest.fixture
def pollers(monkeypatch, tmp_path):
    """``start(sid, key, profile)`` runs a live session's real poller; ``work`` counts what the pollers do."""
    work, turns, started = collections.Counter(), [], {}
    session_db, put = server._session_db, process_registry.completion_queue.put

    def counted_db(session):
        work["store opens"] += 1
        return session_db(session)

    def counted_put(evt, *args, **kwargs):
        work["requeues"] += 1
        return put(evt, *args, **kwargs)

    def submit(_rid, sid, session, text, **_kwargs):
        turns.append((sid, str(text)))
        session["running"] = False
        return True

    monkeypatch.setattr(server, "_sessions", {})
    monkeypatch.setattr(server, "_session_db", counted_db)
    monkeypatch.setattr(process_registry.completion_queue, "put", counted_put)
    monkeypatch.setattr(server, "_run_prompt_submit", submit)
    monkeypatch.setattr(server, "_emit", lambda *_a, **_k: None)
    monkeypatch.setattr(notification_park, "RECHECK_SECONDS", 3600.0, raising=False)
    for name in ("_maybe_fire_tui_loop_tick", "_maybe_fire_tui_heartbeat_tick", "_notif_poll_kanban"):
        monkeypatch.setattr(server, name, lambda *_a, **_k: None)
    monkeypatch.setattr("agent.subagents.background.maybe_sweep_orphaned_completions",
                        lambda _queue: work.update([threading.current_thread().name]))

    def start(sid, key, profile, **extra):
        session = {"profile_home": str(tmp_path / profile), "session_key": key, "agent": None, "history": [],
                   "history_lock": threading.RLock(), "running": False, "transport": None, **extra}
        with server._sessions_lock:
            server._sessions[sid] = session
        stop = server._start_notification_poller(sid, session)
        started[sid] = (stop, next(t for s, t in server._notification_pollers if s is stop))
        return session

    def stop(*sids):
        for sid in sids:
            started[sid][0].set()
        for sid in sids:
            started[sid][1].join(10)
            assert not started.pop(sid)[1].is_alive()

    def passes(count):
        """Wait until every running poller went round its loop ``count`` more times."""
        goal = {thread.name: work[thread.name] + count for _stop, thread in started.values()}
        wait_until(lambda: all(work[name] >= n for name, n in goal.items()), timeout=30, what="poller passes")

    yield start, stop, passes, work, turns, started
    stop(*started)
    while not process_registry.completion_queue.empty():
        process_registry.completion_queue.get_nowait()
    close_all_stores()


@pytest.mark.parametrize("then", ["owner goes idle", "owner closes and is resumed", "owner closes beside a second tab",
                                  "every poller stops"])
def test_a_waiting_notification_costs_nothing_and_reaches_its_owner_once_in_order(pollers, tmp_path, then):
    start, stop, passes, work, turns, started = pollers
    for profile in ("mine", "other-1", "other-2"):
        (tmp_path / profile).mkdir()
        with open_persistence(profile_scope(home=tmp_path / profile)) as db:
            if profile != "mine":
                db.sessions.create(NewSession(session_id=profile, source="tui", model="m"))
                continue
            db.sessions.create(NewSession(session_id="parent", source="tui", model="m"))
            db.sessions.end("parent", "compression")
            db.sessions.create(NewSession(session_id="tip", source="tui", model="m", parent_session_id="parent"))
            db.messages.append("tip", NewMessage(role="user", content="later"))
    # The work started before compression, so only the owner's own store links its key to the live continuation.
    events = [{"type": "completion", "session_id": f"proc_wait_{i}", "session_key": "parent", "task_id": "parent",
               "owner_task_id": "parent", "command": "make", "exit_code": 0, "output": f"RESULT[{i}]"}
              for i in range(3)]
    for profile in ("other-1", "other-2"):
        start(profile, profile, profile)
    if then in ("owner goes idle", "owner closes beside a second tab"):
        start("stale-parent-tab", "parent", "mine")  # the live continuation must still win over it
    owner = start("owner", "tip", "mine", running=True)
    for evt in events:
        process_registry.completion_queue.put(evt)

    queue = process_registry.completion_queue
    wait_until(lambda: len(owner.get("_notification_emitted", ())) == len(events) == queue.qsize(), timeout=30,
               what="the busy owner to show the events and leave them queued")
    passes(2)  # every poller has judged them
    work["store opens"] = work["requeues"] = 0
    passes(2)
    assert (work["store opens"], work["requeues"], turns) == (0, 0, [])

    receiver = "owner"
    if then == "owner goes idle":
        owner["running"] = False
    elif then == "owner closes and is resumed":
        owner["_finalized"] = True
        stop("owner")
        assert notification_park.parked() == events
        passes(2)
        work["store opens"] = 0
        passes(2)
        assert work["store opens"] == 0  # nor do parked ones
        with server._sessions_lock:
            del server._sessions["owner"]
        receiver = "resumed"
        start(receiver, "tip", "mine")
    elif then == "owner closes beside a second tab":
        receiver = "stale-parent-tab"  # it had passed these over while the continuation was live
        owner["_finalized"] = True
        stop("owner")
    else:
        stop(*list(started))
        assert list(process_registry.completion_queue.queue) == events
        start("other-1", "other-1", "other-1")
        start("owner", "tip", "mine")

    delivered = lambda: "".join(text for _sid, text in turns)
    wait_until(lambda: all(evt["output"] in delivered() for evt in events), what="the owner's turn")
    passes(2)
    assert {sid for sid, _text in turns} == {receiver}
    text = delivered()
    assert [text.count(evt["output"]) for evt in events] == [1, 1, 1]
    assert sorted(events, key=lambda evt: text.index(evt["output"])) == events
    assert process_registry.completion_queue.empty() and notification_park.parked() == []


def test_a_result_reaches_the_session_of_the_profile_that_started_the_process(pollers, tmp_path):
    """An API client names its session, so ``main`` can be open in two profiles. Neither takes the other's results or
    watch notices, also while the other is closed; its resumed session still gets them."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from terminal_backends.process_registry import ProcessRegistry, ProcessSession

    start, _stop, passes, _work, turns, _started = pollers
    records = {}
    for profile in ("alice", "bob"):
        (tmp_path / profile).mkdir()
        with open_persistence(profile_scope(home=tmp_path / profile)) as db:
            db.sessions.create(NewSession(session_id="main", source="api_server", model="m"))
        token = set_hermes_home_override(str(tmp_path / profile))
        try:
            records[profile] = ProcessRegistry._new_session("true", "main", "main", "main", str(tmp_path)).owner_home
        finally:
            reset_hermes_home_override(token)

    def finishes(profile, word):
        job = ProcessSession(id=f"proc_{word}", command="make", task_id="main", owner_task_id="main",
                             session_key="main", owner_home=records[profile], watch_patterns=[word])
        process_registry._check_watch_patterns(job, f"seen {word}\n")
        job.exited, job.exit_code, job.output_buffer = True, 0, f"RESULT {word}"
        process_registry._queue_completion(job)

    def got(sid, word):
        text = "".join(text for to, text in turns if to == sid)
        return f"seen {word}" in text and f"RESULT {word}" in text

    start("bob-tab", "main", "bob")
    finishes("alice", "one")
    wait_until(lambda: len(notification_park.parked()) == 2, what="the closed session's events to be kept")
    assert turns == []
    start("alice-tab", "main", "alice")
    wait_until(lambda: got("alice-tab", "one"), what="alice's kept events")
    finishes("alice", "two")
    finishes("bob", "three")
    wait_until(lambda: got("alice-tab", "two") and got("bob-tab", "three"), what="both results")
    passes(2)
    assert not [(sid, text) for sid, text in turns if ("three" in text) is (sid == "alice-tab")]
    # Left in the queue for the open session, not parked by the other one.
    evt = {"type": "completion", "session_key": "main", "owner_home": records["alice"]}
    assert server._notification_event_belongs_elsewhere("bob-tab", server._sessions["bob-tab"], evt)
    assert not server._notification_event_belongs_elsewhere("alice-tab", server._sessions["alice-tab"], evt)


def test_judging_a_burst_reads_each_store_once_and_a_failed_read_is_judged_again(monkeypatch, tmp_path):
    """One pass over many queued results shares its lineage lookups; a verdict that rests on a store that could not be
    read is not remembered, so the owner takes its result on the next pass after the store is back."""
    with open_persistence(profile_scope(home=tmp_path)) as db:
        db.sessions.create(NewSession(session_id="parent", source="tui", model="m"))
        db.sessions.end("parent", "compression")
        db.sessions.create(NewSession(session_id="tip", source="tui", model="m", parent_session_id="parent"))
    opens, broken = collections.Counter(), set()
    session_db = server._session_db

    def counted_db(session):
        opens[session["session_key"]] += 1
        if session["session_key"] in broken:
            raise OSError("store unavailable")
        return session_db(session)

    def live(key):
        return {"profile_home": str(tmp_path), "session_key": key, "running": True}

    stale, owner = live("parent"), live("tip")
    monkeypatch.setattr(server, "_session_db", counted_db)
    monkeypatch.setattr(server, "_sessions", {"stale": stale, "owner": owner})
    events = [{"type": "completion", "session_id": f"proc_burst_{i}", "session_key": "parent", "output": str(i)}
              for i in range(30)]
    try:
        judged = {sid: (notification_park.Passed(), notification_park.Passed()) for sid in ("stale", "owner")}
        assert server._notif_select_queued("stale", stale, events, *judged["stale"]) == []
        assert server._notif_select_queued("owner", owner, events, *judged["owner"]) == events
        assert opens == {"parent": 1, "tip": 1}

        broken.add("tip")  # the owner cannot read its store: its raw key matches the stale parent tab
        foreign, waiting = notification_park.Passed(), notification_park.Passed()
        assert server._notif_select_queued("owner", owner, events, foreign, waiting) == []
        deadlines = {deadline for _evt, deadline in foreign._verdicts.values()}
        assert max(deadlines) - notification_park.time.monotonic() <= notification_park.RETRY_SECONDS
        broken.clear()
        foreign._verdicts = {}  # the short retry verdict has run out
        assert server._notif_select_queued("owner", owner, events, foreign, waiting) == events
        assert opens["tip"] == 3  # one read per pass, the failed one included

        foreign = judged["stale"][0]
        assert foreign
        later = notification_park.time.monotonic() + notification_park.RECHECK_SECONDS
        monkeypatch.setattr(notification_park.time, "monotonic", lambda: later)
        foreign.prune()
        assert foreign._verdicts == {}  # an expired verdict no longer holds its event
    finally:
        close_all_stores()


@pytest.mark.parametrize("failure", ["open yields None", "open raises"])
def test_routing_reads_a_failed_lineage_again_before_parking_a_live_burst(monkeypatch, tmp_path, failure):
    """Selection took the burst off the queue; one failed read while routing must not leave every result unowned
    for the bounded park (four per key) to keep some and drop the rest. A success is still shared by the batch."""
    with open_persistence(profile_scope(home=tmp_path)) as db:
        db.sessions.create(NewSession(session_id="parent", source="tui", model="m"))
        db.sessions.end("parent", "compression")
        db.sessions.create(NewSession(session_id="tip", source="tui", model="m", parent_session_id="parent"))
    owner = {"profile_home": str(tmp_path), "session_key": "tip"}
    monkeypatch.setattr(server, "_sessions", {"ui": owner})
    monkeypatch.setattr(server, "_background_notifications_off", lambda session: False)
    events = [{"type": "completion", "session_id": f"proc_route_{i}", "session_key": "parent"}
              for i in range(notification_park.MAX_PARKED_PER_KEY + 2)]
    emitted = {server._notification_event_dedup_key(evt) for evt in events}
    routed, opens = [], []
    session_db = server._session_db

    @contextlib.contextmanager
    def failing():
        if failure == "open raises":
            raise OSError("store unavailable")
        yield None

    def first_read_fails(session):
        opens.append(session)
        return failing() if len(opens) == 1 else session_db(session)

    try:
        ready = server._notif_select_queued("ui", owner, events, notification_park.Passed(), notification_park.Passed())
        assert ready == events
        monkeypatch.setattr(server, "_session_db", first_read_fails)
        server._notif_handle_ready(
            "ui", owner, ready, emitted, process_registry, lambda evt: "done", [],
            dispatch=lambda sid, session, batch, *_: routed.extend(evt for evt, _text in batch))
        assert routed == events
        assert len(opens) == 2  # the failed read, then one success every later gate reuses
        assert not notification_park.parked()
    finally:
        notification_park.clear()
        close_all_stores()


@pytest.mark.parametrize("failure", ["open raises", "read is locked"])
def test_an_unreadable_store_still_routes_the_burst_to_the_tab_that_compressed_away_from_its_key(
        monkeypatch, tmp_path, failure):
    """The tip compressed ``parent`` -> ``tip`` in this process while a stale tab stayed on ``parent``; an unrelated
    chat shares the profile. While that store cannot be read (a locked read fails below ``resolve_resume_target``,
    which answers with the key itself), the tip still takes the whole burst keyed on ``parent``, from the shared queue
    and through routing, and the stale tab none; nothing waits for the bounded park, and the unrelated chat keeps
    taking its own result."""
    from persistence.sqlite._holder import StoreHolder

    with open_persistence(profile_scope(home=tmp_path / "work")) as db:
        db.sessions.create(NewSession(session_id="parent", source="tui", model="m"))
        db.sessions.end("parent", "compression")
        db.sessions.create(NewSession(session_id="tip", source="tui", model="m", parent_session_id="parent"))
        db.sessions.create(NewSession(session_id="other", source="tui", model="m"))
    session_db, read_ctx = server._session_db, StoreHolder._read_ctx

    def flaky_db(session):
        if failure == "open raises":
            raise OSError("store unavailable")
        return session_db(session)

    class Locked:  # the connection is handed out; its statements fail, as under another writer's lock
        def execute(self, *_args):
            raise sqlite3.OperationalError("database is locked")

    @contextlib.contextmanager
    def flaky_read(holder, *args, **kwargs):
        if failure == "read is locked":
            yield Locked()
            return
        with read_ctx(holder, *args, **kwargs) as conn:
            yield conn

    def live(key):
        return {"profile_home": str(tmp_path / "work"), "session_key": key, "history_lock": threading.RLock()}

    tabs = {"stale": live("parent"), "owner": live("parent"), "chat": live("other")}
    server._adopt_continuation_key(tabs["owner"], "tip")
    monkeypatch.setattr(server, "_sessions", tabs)
    monkeypatch.setattr(server, "_background_notifications_off", lambda session: False)
    monkeypatch.setattr(server, "_session_db", flaky_db)
    monkeypatch.setattr(StoreHolder, "_read_ctx", flaky_read)
    burst = [{"type": "completion", "session_id": f"proc_outage_{i}", "session_key": "parent"}
             for i in range(notification_park.MAX_PARKED_PER_KEY + 2)]
    chat = {"type": "completion", "session_id": "proc_chat", "session_key": "other"}
    events = [*burst, chat]
    emitted = {server._notification_event_dedup_key(evt) for evt in events}
    turns, handed_back = collections.defaultdict(list), []

    def select(sid):
        return server._notif_select_queued(sid, tabs[sid], events, notification_park.Passed(),
                                           notification_park.Passed())

    def route(sid, batch):
        server._notif_handle_ready(sid, tabs[sid], batch, emitted, process_registry, lambda evt: "done", handed_back,
                                   dispatch=lambda s, _ss, run, *_: turns[s].extend(evt for evt, _t in run))

    try:
        assert (select("stale"), select("owner"), select("chat")) == ([], burst, [chat])
        route("stale", list(burst))  # a pass that took them before the store failed hands them back
        delivered = lambda: {sid: run for sid, run in turns.items() if run}
        assert (delivered(), handed_back) == ({}, burst)
        route("owner", burst)
        route("chat", [chat])
        assert delivered() == {"owner": burst, "chat": [chat]}
        assert notification_park.parked() == []
    finally:
        notification_park.clear()
        close_all_stores()


def test_the_stale_parent_never_folds_the_tips_result_into_its_queued_prompt(monkeypatch, tmp_path):
    """The queued-prompt drain gates on ownership alone: the raw parent key is not the stale tab's while the tip is
    live, even with a healthy store."""
    with open_persistence(profile_scope(home=tmp_path)) as db:
        db.sessions.create(NewSession(session_id="parent", source="tui", model="m"))
        db.sessions.end("parent", "compression")
        db.sessions.create(NewSession(session_id="tip", source="tui", model="m", parent_session_id="parent"))
    stale = {"profile_home": str(tmp_path), "session_key": "parent", "history_lock": threading.RLock()}
    owner = {"profile_home": str(tmp_path), "session_key": "tip", "history_lock": threading.RLock()}
    monkeypatch.setattr(server, "_sessions", {"stale": stale, "owner": owner})
    monkeypatch.setattr(server, "_background_notifications_off", lambda session: False)
    evt = {"type": "completion", "session_id": "proc_fold", "session_key": "parent", "command": "make",
           "exit_code": 0, "output": "RESULT"}
    queue = process_registry.completion_queue
    queue.put(evt)
    try:
        text, _settle = server._notif_take_for_turn("stale", stale)
        assert text is None
        assert list(queue.queue) == [evt]
        assert server._session_owns_notification_event("owner", owner, evt)
    finally:
        while not queue.empty():
            queue.get_nowait()
        close_all_stores()
