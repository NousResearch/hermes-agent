"""An open clarify wait is measured from the user's last interaction (regression for #33567).

``client.activity`` reports from the Desktop window reach ``gateway.session_presence.report``; an
applied non-``away`` report pushes the deadline of the open clarify requests of the named sessions
(``now + clarify_timeout``) in the owner's registry, and a connection-level report naming no session
(``sessions: []``: the Desktop's view is unroutable on a shared socket) pushes those of the sessions
attached to that same transport. ``away`` and stale reports never extend, silence still times out,
a ``timeout=0`` wait is over at once and cannot be revived, and an unlimited wait
(``agent.clarify_timeout <= 0``, i.e. ``timeout=None`` here) stays unlimited. The clock is the
request registry's own ``time``: no sleeping.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

from tests.waiting import wait_until


class _Clock:
    def __init__(self, start=1000.0):
        self.now = start
        self.ticks = 0

    def monotonic(self):
        self.ticks += 1
        return self.now


class _Peer:
    def __init__(self):
        self.frames = []

    def write(self, frame):
        self.frames.append(frame)
        return True

    def close(self):
        pass


def _wire(monkeypatch):
    from gateway import session_server_requests as requests
    from gateway.session_events import SessionEvents
    clock = _Clock()
    monkeypatch.setattr(requests, "time", SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(requests, "_POLL_S", 0.01)
    events, peer = SessionEvents(), _Peer()
    events.fanout.attach(peer)
    return requests, clock, events, peer


def _transport():
    from gateway.session_presence import ClientPresence
    return SimpleNamespace(client_presence=ClientPresence())


def _attach(transport, session_ids, profile="p"):
    """Give *transport* an authority whose live sessions are *session_ids*, all attached to it."""
    live = {sid: SimpleNamespace(subscribers={"a": SimpleNamespace(transport_id="tid")}) for sid in session_ids}
    authority = SimpleNamespace(profile_id=profile, sessions=live, events={"tid": transport}, runner=None)
    transport.authority_connection = SimpleNamespace(authority=authority)
    return authority


def _report(transport, sessions, now, **extra):
    from gateway.session_presence import report
    assert report(transport, {"sessions": sessions, "idle_seconds": 0, "basis": "system", **extra},
                  now=now) is None


def _clarify_frame(peer):
    return next((f for f in peer.frames if f.get("method") == "clarify"), None)


def _cancel_reasons(peer):
    return [f["params"]["payload"]["reason"] for f in peer.frames
            if f.get("params", {}).get("type") == "request.cancel"]


def _start(requests, events, peer, timeout, session_id="s1"):
    out = {}
    worker = threading.Thread(target=lambda: out.update(result=requests.ask_viewer_result(
        events, session_id, "clarify", {"questions": []}, timeout=timeout)), daemon=True)
    worker.start()
    frame = wait_until(lambda: _clarify_frame(peer), what="clarify request frame")
    return worker, out, frame


def test_activity_report_extends_the_wait_and_silence_still_times_out(monkeypatch):
    requests, clock, events, peer = _wire(monkeypatch)
    worker, out, _frame = _start(requests, events, peer, 10.0)
    transport = _transport()

    clock.now = 1009.0
    _report(transport, ["s1"], clock.now)  # deadline 1010 -> 1019
    clock.now = 1015.0  # past the original deadline
    ticks = clock.ticks + 3
    wait_until(lambda: clock.ticks >= ticks, what="waiter re-read its deadline")
    assert worker.is_alive() and requests.waiting(events, "s1", "clarify")

    clock.now = 1020.0  # past the extended deadline 1019: silence still times out
    worker.join(5)
    assert not worker.is_alive()
    assert out["result"] is None
    assert _cancel_reasons(peer) == ["timeout"]
    assert requests.touch_open(["s1"]) == 0  # settled: no-op


def test_a_stale_report_does_not_extend_the_wait(monkeypatch):
    requests, clock, events, peer = _wire(monkeypatch)
    worker, out, _frame = _start(requests, events, peer, 10.0)
    transport = _transport()

    clock.now = 1009.0
    _report(transport, ["s1"], clock.now)  # deadline 1010 -> 1019
    clock.now = 1015.0
    _report(transport, ["s1"], 1008.0)  # reported_at older than 1009: ignored, would have pushed to 1025
    clock.now = 1020.0  # past the extended deadline 1019 it kept
    worker.join(5)
    assert not worker.is_alive()
    assert out["result"] is None
    assert _cancel_reasons(peer) == ["timeout"]


def test_a_zero_timeout_is_over_at_once_and_no_report_revives_it(monkeypatch):
    requests, clock, events, peer = _wire(monkeypatch)
    worker, out, _frame = _start(requests, events, peer, 0)
    transport = _transport()

    worker.join(5)
    assert not worker.is_alive()
    assert out["result"] is None
    assert _cancel_reasons(peer) == ["timeout"]
    clock.now = 1000.5
    _report(transport, ["s1"], clock.now)
    assert requests.touch_open(["s1"]) == 0


def test_a_connection_level_report_extends_the_wait_of_its_attached_sessions(monkeypatch):
    requests, clock, events, peer = _wire(monkeypatch)
    worker, out, _frame = _start(requests, events, peer, 10.0)
    transport = _transport()
    _attach(transport, ["s1"])

    clock.now = 1009.0
    _report(transport, [], clock.now, can_alert=True)  # no session named: its own attachment s1, 1010 -> 1019
    clock.now = 1015.0  # past the original deadline
    ticks = clock.ticks + 3
    wait_until(lambda: clock.ticks >= ticks, what="waiter re-read its deadline")
    assert worker.is_alive() and requests.waiting(events, "s1", "clarify")

    clock.now = 1020.0
    worker.join(5)
    assert not worker.is_alive()
    assert out["result"] is None
    assert _cancel_reasons(peer) == ["timeout"]


def test_a_connection_level_report_leaves_sessions_of_other_transports_alone(monkeypatch):
    requests, clock, events, peer = _wire(monkeypatch)
    worker, out, _frame = _start(requests, events, peer, 10.0, session_id="s2")
    mine, other = _transport(), _transport()
    _attach(mine, ["s1"])
    _attach(other, ["s2"], profile="q")

    clock.now = 1005.0
    _report(mine, [], clock.now, can_alert=True)  # mine shows s1 only; the waiting request is other's s2
    clock.now = 1011.0  # deadline 1010 untouched
    worker.join(5)
    assert not worker.is_alive()
    assert out["result"] is None
    assert _cancel_reasons(peer) == ["timeout"]


def test_away_report_does_not_extend_the_wait(monkeypatch):
    requests, clock, events, peer = _wire(monkeypatch)
    worker, out, _frame = _start(requests, events, peer, 10.0)
    transport = _transport()

    clock.now = 1005.0
    _report(transport, ["s1"], clock.now, away=True)
    clock.now = 1011.0  # deadline 1010 unchanged
    worker.join(5)
    assert not worker.is_alive()
    assert out["result"] is None
    assert _cancel_reasons(peer) == ["timeout"]


def test_unlimited_wait_gets_no_deadline_from_activity(monkeypatch):
    requests, clock, events, peer = _wire(monkeypatch)
    worker, out, frame = _start(requests, events, peer, None)
    transport = _transport()

    clock.now = 1_000_000.0
    _report(transport, ["s1"], clock.now)
    assert requests.touch_open(["s1"]) == 0
    ticks = clock.ticks + 3
    wait_until(lambda: clock.ticks >= ticks, what="waiter still waiting")
    assert worker.is_alive()

    assert requests.resolve({"id": frame["id"], "result": {"answers": {}, "outcome": "submitted"}})
    worker.join(5)
    assert not worker.is_alive()
    assert out["result"] == {"answers": {}, "outcome": "submitted"}
