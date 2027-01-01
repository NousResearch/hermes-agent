"""Orphan callbacks own only their detachment, never a later reconnect."""

from contextlib import nullcontext
import logging
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tui_gateway import server


@pytest.mark.parametrize("phase", ["before_callback", "before_continuation", "before_initial_timer", "cold_resume_claim"])
def test_obsolete_orphan_cannot_replace_new_detachment(monkeypatch, phase):
    timers = []

    class Timer:
        def __init__(self, delay, callback):
            self.callback = callback
            timers.append(self)

        def start(self):
            pass

        def cancel(self):
            pass  # A dispatched callback can still execute after cancel().

    sid = "generation-race"
    session = dict(transport=server._detached_ws_transport, running=True,
                   agent=SimpleNamespace(get_activity_summary=lambda: {"seconds_since_activity": 0}))
    monkeypatch.setattr(server, "_sessions", {sid: session})
    monkeypatch.setattr(server, "_pending_ws_reaps", {})
    monkeypatch.setattr(server.threading, "Timer", Timer)
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 20)
    monkeypatch.setattr(server, "_WS_ORPHAN_ACTIVITY_STALE_S", 600)
    monkeypatch.setattr(server, "_session_has_active_delegations", lambda *a: False)
    if phase == "before_initial_timer":
        transport = object()
        session["transport"] = transport
        newest = None

        class DisconnectLock:
            def __enter__(self):
                pass

            def __exit__(self, *args):
                # A new client reconnects and drops as the old disconnect
                # releases its claim, before any out-of-lock scheduling.
                nonlocal newest
                server._cancel_ws_orphan_reap(sid)
                server._schedule_ws_orphan_reap(sid)
                newest = timers[-1]

        monkeypatch.setattr(server, "_session_resume_lock", DisconnectLock())
        assert server._close_sessions_for_transport(transport) == (0, 1)
        assert server._pending_ws_reaps[sid] is newest
        return
    server._schedule_ws_orphan_reap(sid)
    old = timers[-1]
    if phase == "cold_resume_claim":
        # A cold resume missed the live lookup before a concurrent resume won.
        # Its claim discovers that winner while orphan interrupt I/O is in flight.
        session["session_key"] = sid
        monkeypatch.setattr(server, "_WS_ORPHAN_ACTIVITY_STALE_S", 0)
        replies = []

        def resume_during_interrupt(*a, **kw):
            ctx = server._Resume(1, {}, sid)
            replies.append(ctx.claim("unused", {}))

        monkeypatch.setattr(server, "_interrupt_session_turn", resume_during_interrupt)
        old.callback()
        assert replies[0]["error"]["code"] == 4009
        assert session["transport"] is server._detached_ws_transport
        assert session["_client_gone_interrupt_requested"]
        assert len(timers) == 2
        assert server._pending_ws_reaps[sid] is timers[-1]
        return

    def redetach():
        server._cancel_ws_orphan_reap(sid)
        session["transport"] = server._detached_ws_transport
        server._schedule_ws_orphan_reap(sid)
        return timers[-1]

    if phase == "before_callback":
        newest = redetach()
    else:
        # Interrupt I/O runs outside the resume lock. A reconnect/redetach
        # can win before the old callback registers its next poll.
        monkeypatch.setattr(server, "_WS_ORPHAN_ACTIVITY_STALE_S", 0)
        def interrupt(*a, **kw):
            nonlocal newest
            session.pop("_client_gone_interrupt_requested", None)
            newest = redetach()
        monkeypatch.setattr(server, "_interrupt_session_turn", interrupt)
        newest = None
    old.callback()
    assert server._pending_ws_reaps[sid] is newest
    assert timers == [old, newest]


@pytest.mark.parametrize("transition", ["retire", "redetach"])
def test_orphan_interrupt_claim_clears_when_session_leaves_detached_state(monkeypatch, transition):
    timers = []

    class Timer:
        def __init__(self, _delay, callback):
            self.callback = callback
            timers.append(self)

        def start(self):
            pass

        def cancel(self):
            pass

    sid = "writer-rebound"
    session = dict(transport=server._detached_ws_transport, running=True)
    monkeypatch.setattr(server, "_sessions", {sid: session})
    monkeypatch.setattr(server, "_pending_ws_reaps", {})
    monkeypatch.setattr(server.threading, "Timer", Timer)
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 20)
    monkeypatch.setattr(server, "_WS_ORPHAN_ACTIVITY_STALE_S", 0)
    monkeypatch.setattr(server, "_session_has_active_delegations", lambda *a: False)
    monkeypatch.setattr(server, "_interrupt_session_turn", lambda *a, **kw: False)

    server._schedule_ws_orphan_reap(sid)
    timers[0].callback()
    assert session["_client_gone_interrupt_requested"]

    session["transport"] = object()
    if transition == "redetach":
        # The bypass writer disconnects before the old settlement can retire.
        assert server._close_sessions_for_transport(session["transport"]) == (0, 1)
        timers[2].callback()
        assert session["_client_gone_interrupt_requested"]
        assert session["_client_gone_interrupt_polls"] == 1
        replacement = server._pending_ws_reaps[sid]
        timers[1].callback()
        assert server._pending_ws_reaps[sid] is replacement
        assert session["_client_gone_interrupt_requested"]
        return
    timers[1].callback()

    assert "_client_gone_interrupt_requested" not in session
    assert "_client_gone_interrupt_polls" not in session
    assert server._reattach_refusal(1, sid, session) is None
    assert sid not in server._pending_ws_reaps


@pytest.mark.parametrize("path", ["unpersisted", "reuse", "eager", "activate", "prompt"])
@pytest.mark.parametrize("claim", ["already_claimed", "wins_lock", "retired"])
def test_reconnect_cannot_cross_orphan_interrupt_claim(monkeypatch, path, claim):
    sid = "interrupt-race"
    session = dict(transport=server._detached_ws_transport, running=True,
                   history_lock=threading.Lock(), history=[], session_key="stored",
                   agent=SimpleNamespace(model="test"), queued_prompt=None)
    session["_client_gone_interrupt_requested"] = claim == "already_claimed"
    monkeypatch.setattr(server, "_sessions", {sid: session})
    monkeypatch.setattr(server, "_pending_ws_reaps", {sid: Mock()})
    transport = object()
    monkeypatch.setattr(server, "current_transport", lambda: transport)
    monkeypatch.setattr(server, "_resolve_model", lambda: "test")
    monkeypatch.setattr(server, "_ensure_active_session_slot", lambda *a: None)
    monkeypatch.setattr(server, "_legacy_group_fence_error", lambda *a: None)
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda *a: False)
    monkeypatch.setattr(server, "_load_dashboard_process_isolation_config", lambda: {})
    monkeypatch.setattr(server, "_handle_busy_submit", lambda *a, **kw: {"result": {"queued": True}})
    monkeypatch.setattr(server, "_sess", lambda *a: (session, None))

    class ResumeLock:
        held = False

        def __enter__(self):
            assert not self.held, "resume path recursively acquired a non-reentrant lock"
            self.held = True
            if claim == "wins_lock":
                session["_client_gone_interrupt_requested"] = True
            elif claim == "retired":
                server._sessions.pop(sid, None)

        def __exit__(self, *args):
            self.held = False

    monkeypatch.setattr(server, "_session_resume_lock", ResumeLock())
    ctx = SimpleNamespace(rid=1, owns_db=False, db=None, cols=80, omit_messages=True,
                          defer_history=False, target="stored", profile=None,
                          profile_home=None, profile_resume_cwd=None, found={},
                          messages=lambda history: [], mint=lambda: ("unused", "tui", "."),
                          restore=lambda: ([], [], []), display_prefix=lambda: [],
                          inline_images=True)
    if path == "eager":
        monkeypatch.setattr(server, "_profile_build_scope", lambda *a: nullcontext())
        monkeypatch.setattr(server, "_make_agent_in_context", lambda *a, **kw: Mock())
        monkeypatch.setattr(server, "_find_live_session_by_key", lambda *a: (sid, session))
        response = server._resume_eager(ctx)
    elif path == "unpersisted":
        response = server._resume_live_unpersisted(ctx, sid, session)
    elif path == "reuse":
        response = server._resume_reuse_live(ctx, sid, session)
    else:
        name, extra = {"activate": ("session.activate", {"omit_messages": True}),
                       "prompt": ("prompt.submit", {"text": "continue"})}[path]
        response = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": name,
                                          "params": {"session_id": sid, **extra}})
    assert response.get("error", {}).get("code") == (4007 if claim == "retired" else 4009)
    assert session["transport"] is server._detached_ws_transport
    assert sid in server._pending_ws_reaps
    assert session["queued_prompt"] is None


@pytest.mark.parametrize("path", ["unpersisted", "reuse", "prompt"])
@pytest.mark.parametrize("socket", ["closed", "live"])
def test_late_rpc_from_closed_socket_keeps_orphan_reap_armed(monkeypatch, path, socket):
    """A resume/submit whose socket already closed (disconnect cleanup ran first, so nothing detaches it
    again) must not cancel the orphan reap: the client is not back. A live socket still cancels it."""
    sid = "late-rebind"
    session = dict(transport=server._detached_ws_transport, running=True, history_lock=threading.Lock(),
                   history=[], session_key="stored", agent=SimpleNamespace(model="test"), queued_prompt=None)
    timers = []

    class Timer:
        def __init__(self, delay, callback):
            timers.append(self)

        def start(self):
            pass

        def cancel(self):
            pass

    class Socket:
        _closed = socket == "closed"

        def send(self, *a, **kw):
            pass

    transport = Socket()
    monkeypatch.setattr(server, "_sessions", {sid: session})
    monkeypatch.setattr(server, "_pending_ws_reaps", {sid: Mock()})
    monkeypatch.setattr(server.threading, "Timer", Timer)
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 20)
    monkeypatch.setattr(server, "current_transport", lambda: transport)
    monkeypatch.setattr(server, "_resolve_model", lambda: "test")
    monkeypatch.setattr(server, "_ensure_active_session_slot", lambda *a: None)
    monkeypatch.setattr(server, "_legacy_group_fence_error", lambda *a: None)
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda *a: False)
    monkeypatch.setattr(server, "_load_dashboard_process_isolation_config", lambda: {})
    monkeypatch.setattr(server, "_handle_busy_submit", lambda *a, **kw: {"result": {"status": "queued"}})
    monkeypatch.setattr(server, "_sess", lambda *a: (session, None))
    ctx = SimpleNamespace(rid=1, owns_db=False, db=None, cols=80, omit_messages=True,
                          defer_history=False, target="stored", profile=None,
                          profile_home=None, profile_resume_cwd=None, found={},
                          messages=lambda history: [], mint=lambda: ("unused", "tui", "."),
                          restore=lambda: ([], [], []), display_prefix=lambda: [],
                          inline_images=True)
    if path == "unpersisted":
        response = server._resume_live_unpersisted(ctx, sid, session)
    elif path == "reuse":
        response = server._resume_reuse_live(ctx, sid, session)
    else:
        response = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "prompt.submit",
                                          "params": {"session_id": sid, "text": "continue"}})
    assert "error" not in response
    if socket == "closed":
        assert session["transport"] is server._detached_ws_transport
        assert sid in server._pending_ws_reaps  # left armed (unpersisted/prompt) or re-armed (reuse cancels first)
    else:
        assert session["transport"] is transport
        assert sid not in server._pending_ws_reaps


def test_ws_orphan_reap_rearms_after_system_sleep(monkeypatch):
    """A reap timer the host slept through re-arms instead of reaping.

    Regression for #44183: threading.Timer's wait elapses in wall-clock time
    on macOS, so closing the lid for longer than the grace made the timer
    fire at the instant of wake — before the Desktop app could reconnect —
    and every >20s sleep/wake cycle 404'd the open session. The reap must
    grant the full grace window in *awake* (monotonic) time.
    """
    timers = []

    class Timer:
        def __init__(self, interval, callback):
            self.interval = interval
            self.callback = callback
            timers.append(self)

        def start(self):
            pass

        def cancel(self):
            pass

    sid = "slept-through-grace"
    reaped = []
    # Two clocks. monotonic advances only while the host is awake; wall
    # advances through sleep too. Their divergence is the host sleep time.
    clocks = {"monotonic": 1000.0, "wall": 5000.0}

    def sleep_host(seconds):
        clocks["wall"] += seconds  # the wall clock runs during sleep
        clocks["monotonic"] += 0.0  # mach_absolute_time does not

    def stay_awake(seconds):
        clocks["wall"] += seconds
        clocks["monotonic"] += seconds

    session = dict(transport=server._detached_ws_transport, running=False)
    monkeypatch.setattr(server, "_sessions", {sid: session})
    monkeypatch.setattr(server, "_pending_ws_reaps", {})
    monkeypatch.setattr(server.threading, "Timer", Timer)
    monkeypatch.setattr(server.time, "monotonic", lambda: clocks["monotonic"])
    monkeypatch.setattr(server.time, "time", lambda: clocks["wall"])
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 20)
    monkeypatch.setattr(server, "_pop_session_by_id", lambda s: reaped.append(s) or session)

    server._schedule_ws_orphan_reap(sid)
    assert len(timers) == 1
    assert timers[0].interval == 20

    # Host sleeps 2s into the grace: the wall-clock wait expires during the
    # sleep and the timer fires at wake with only 2s of awake time elapsed —
    # spared, re-armed for the remaining 18s of AWAKE grace.
    stay_awake(2.0)
    sleep_host(40.0)
    timers[0].callback()
    assert reaped == []
    assert len(timers) == 2
    assert abs(timers[1].interval - 18.0) < 1e-9
    assert server._pending_ws_reaps[sid] is timers[1]

    # The re-armed timer runs its full remainder awake: reap proceeds.
    stay_awake(18.0)
    timers[1].callback()
    assert reaped == [sid]


def test_ws_orphan_reap_rearm_spares_post_wake_reconnect(monkeypatch):
    """A session that reconnects within the post-wake grace is not reaped."""
    timers = []

    class Timer:
        def __init__(self, interval, callback):
            self.interval = interval
            self.callback = callback
            timers.append(self)

        def start(self):
            pass

        def cancel(self):
            pass

    class LiveTransport:
        def write(self, *a, **kw):
            return True

    sid = "woke-and-reconnected"
    reaped = []
    clocks = {"monotonic": 1000.0, "wall": 5000.0}
    session = dict(transport=server._detached_ws_transport, running=False)
    monkeypatch.setattr(server, "_sessions", {sid: session})
    monkeypatch.setattr(server, "_pending_ws_reaps", {})
    monkeypatch.setattr(server.threading, "Timer", Timer)
    monkeypatch.setattr(server.time, "monotonic", lambda: clocks["monotonic"])
    monkeypatch.setattr(server.time, "time", lambda: clocks["wall"])
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 20)
    monkeypatch.setattr(server, "_pop_session_by_id", lambda s: reaped.append(s) or session)

    server._schedule_ws_orphan_reap(sid)
    clocks["monotonic"] += 2.0
    clocks["wall"] += 2.0
    clocks["wall"] += 40.0  # host sleeps through the wall-clock wait
    timers[0].callback()
    assert len(timers) == 2  # slept through the wait — re-armed

    # Desktop reconnects (session.resume re-binds a live transport) before
    # the re-armed remainder elapses: the reap is a no-op and the chain stops.
    server._cancel_ws_orphan_reap(sid)
    session["transport"] = LiveTransport()
    clocks["monotonic"] += 18.0
    clocks["wall"] += 18.0
    timers[1].callback()
    assert reaped == []


def test_exhausted_interrupt_budget_keeps_the_session_open(monkeypatch, caplog):
    """A detached turn that never settles inside the interrupt poll budget but
    is producing again must not have its row ended underneath it: at budget
    exhaustion the reaper keeps the session, slows the poll to the grace
    cadence, warns once for the detachment, and releases the interrupt claim
    (so a reattach is not fenced with 4009); once the turn settles, the
    session is torn down exactly once and the timer chain ends."""
    timers = []

    class Timer:
        def __init__(self, delay, callback):
            self.delay = delay
            self.callback = callback
            timers.append(self)

        def start(self):
            pass

        def cancel(self):
            pass

    sid = "slow-detached-turn"
    activity = {"seconds_since_activity": 999.0}  # stale while the budget burns
    session = dict(
        transport=server._detached_ws_transport,
        running=True,
        agent=SimpleNamespace(get_activity_summary=lambda: dict(activity)),
    )
    interrupts = []
    teardowns = []
    monkeypatch.setattr(server, "_sessions", {sid: session})
    monkeypatch.setattr(server, "_pending_ws_reaps", {})
    monkeypatch.setattr(server.threading, "Timer", Timer)
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 20)
    monkeypatch.setattr(server, "_WS_ORPHAN_ACTIVITY_STALE_S", 600)
    monkeypatch.setattr(server, "_session_has_active_delegations", lambda *a: False)
    monkeypatch.setattr(server, "_interrupt_session_turn",
                        lambda *a, **kw: interrupts.append(a) or False)
    monkeypatch.setattr(server, "_teardown_popped_session",
                        lambda s, **kw: teardowns.append(s) or True)

    server._schedule_ws_orphan_reap(sid)
    assert server._pending_ws_reaps[sid] is timers[-1]

    # First fire: the stale detached turn is interrupted once and polled at 1s.
    timers[-1].callback()
    assert session.get("_client_gone_interrupt_requested")
    assert len(interrupts) == 1
    assert timers[-1].delay == server._WS_ORPHAN_INTERRUPT_REAP_POLL_S

    # Burn the rest of the budget with the activity clock still stale.
    for _ in range(server._WS_ORPHAN_INTERRUPT_REAP_MAX_POLLS - 1):
        timers[-1].callback()
    assert session["_client_gone_interrupt_polls"] == server._WS_ORPHAN_INTERRUPT_REAP_MAX_POLLS
    assert sid in server._sessions

    # The turn starts producing again just as the budget runs out: the next
    # poll takes the bounded-recovery path instead of ending the session.
    activity["seconds_since_activity"] = 0
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="tui_gateway.server"):
        timers[-1].callback()
    assert sid in server._sessions
    assert session.get("running") is True
    assert session.get("_client_gone_slow_poll_logged") is True
    assert len([r for r in caplog.records if "producing again" in r.getMessage()]) == 1
    # The claim and the budget are released: no 4009 fence, fresh polls later.
    assert "_client_gone_interrupt_requested" not in session
    assert "_client_gone_interrupt_polls" not in session
    assert server._reattach_refusal(1, sid, session) is None
    # The poll slowed to the actual grace cadence (20s), not the 1s poll.
    assert timers[-1].delay == server._WS_ORPHAN_REAP_GRACE_S == 20
    assert server._pending_ws_reaps.get(sid) is timers[-1]
    assert len(interrupts) == 1  # no second interrupt while the turn produces

    # While the turn keeps producing, the grace poll just defers — no second
    # warning for this detachment, no new interrupt.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="tui_gateway.server"):
        timers[-1].callback()
    assert not [r for r in caplog.records if "producing again" in r.getMessage()]
    assert timers[-1].delay == server._WS_ORPHAN_REAP_GRACE_S
    assert len(interrupts) == 1

    # The turn settles: the session is torn down exactly once and no timer
    # is left chained.
    session["running"] = False
    timer_count = len(timers)
    timers[-1].callback()
    assert sid not in server._sessions
    assert teardowns == [session]
    assert sid not in server._pending_ws_reaps
    assert len(timers) == timer_count


def test_exhausted_interrupt_budget_reaps_a_stuck_turn(monkeypatch, caplog):
    """The bounded path survives the slow-poll change: a detached turn whose
    activity clock stays stale for the whole interrupt poll budget is
    force-reaped at budget exhaustion — the session and its timer do not
    park forever."""
    timers = []

    class Timer:
        def __init__(self, delay, callback):
            self.delay = delay
            self.callback = callback
            timers.append(self)

        def start(self):
            pass

        def cancel(self):
            pass

    sid = "stuck-detached-turn"
    session = dict(
        transport=server._detached_ws_transport,
        running=True,
        agent=SimpleNamespace(get_activity_summary=lambda: {"seconds_since_activity": 999.0}),
    )
    teardowns = []
    monkeypatch.setattr(server, "_sessions", {sid: session})
    monkeypatch.setattr(server, "_pending_ws_reaps", {})
    monkeypatch.setattr(server.threading, "Timer", Timer)
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 20)
    monkeypatch.setattr(server, "_WS_ORPHAN_ACTIVITY_STALE_S", 600)
    monkeypatch.setattr(server, "_session_has_active_delegations", lambda *a: False)
    monkeypatch.setattr(server, "_interrupt_session_turn", lambda *a, **kw: False)
    monkeypatch.setattr(server, "_teardown_popped_session",
                        lambda s, **kw: teardowns.append(s) or True)

    server._schedule_ws_orphan_reap(sid)
    # Burn the whole budget: the session survives every poll inside it.
    for _ in range(server._WS_ORPHAN_INTERRUPT_REAP_MAX_POLLS):
        timers[-1].callback()
        assert sid in server._sessions
    assert session["_client_gone_interrupt_polls"] == server._WS_ORPHAN_INTERRUPT_REAP_MAX_POLLS

    # One more poll crosses the budget with the activity clock still stale:
    # force-reap. The row ends, teardown runs once, no timer stays chained.
    timer_count = len(timers)
    with caplog.at_level(logging.ERROR, logger="tui_gateway.server"):
        timers[-1].callback()
    assert sid not in server._sessions
    assert teardowns == [session]
    assert sid not in server._pending_ws_reaps
    assert len(timers) == timer_count
    assert any("force-reaping" in r.getMessage() for r in caplog.records)
