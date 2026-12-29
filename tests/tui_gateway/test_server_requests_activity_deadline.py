"""A waiting clarify request follows the user's interaction (regression for #33567).

``client.activity`` reports extend the deadline of the open clarify requests of the sessions they
name (``now + clarify_timeout``) in the standalone sidecar registry too: ``send`` waits in slices
and re-reads its mutable deadline, ``touch`` / ``touch_open`` push it. ``away`` never extends,
silence still times out with ``request.cancel reason="timeout"``, ``timeout=0`` stays the immediate
timeout it always was, and a request without a deadline (``timeout=None``) stays unlimited.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from tests.waiting import wait_until
from tui_gateway import server_requests


class _Clock:
    def __init__(self, start=1000.0):
        self.now = start
        self.ticks = 0

    def monotonic(self):
        self.ticks += 1
        return self.now


@pytest.fixture()
def wire(monkeypatch):
    frames: list[tuple[str, dict]] = []
    clock = _Clock()
    monkeypatch.setattr(server_requests, "time", SimpleNamespace(time=lambda: 0.0, monotonic=clock.monotonic))
    monkeypatch.setattr(server_requests, "_POLL_S", 0.01)
    monkeypatch.setattr(server_requests, "_write", lambda frame: frames.append(("request", frame)))
    monkeypatch.setattr(server_requests, "_emit",
                        lambda event, sid, payload: frames.append((event, payload)))
    monkeypatch.setattr(server_requests, "_answerable", lambda sid: True)
    server_requests.reset_for_tests()
    yield frames, clock
    server_requests.reset_for_tests()


_QUESTIONS = [{"qid": "q0", "question": "Pick one"}]


def _start(sid, timeout, qids=None):
    out = {}
    worker = threading.Thread(target=lambda: out.update(
        result=server_requests.send("clarify", sid, {"questions": _QUESTIONS}, timeout=timeout, qids=qids)),
        daemon=True)
    worker.start()
    wait_until(lambda: server_requests.open_requests(sid), what="clarify request open")
    return worker, out


def _transport():
    from gateway.session_presence import ClientPresence
    return SimpleNamespace(client_presence=ClientPresence())


def _report(transport, now, **extra):
    from gateway.session_presence import report
    assert report(transport, {"sessions": ["s1"], "idle_seconds": 0, "basis": "system", **extra},
                  now=now) is None


def _cancels(frames):
    return [payload for event, payload in frames if event == "request.cancel"]


def test_activity_report_extends_the_wait_and_silence_still_times_out(wire):
    frames, clock = wire
    worker, out = _start("s1", 10.0, ["q0"])
    transport = _transport()

    clock.now = 1009.0
    _report(transport, clock.now)  # deadline 1010 -> 1019
    clock.now = 1015.0  # past the original deadline
    ticks = clock.ticks + 3
    wait_until(lambda: clock.ticks >= ticks, what="waiter re-read its deadline")
    assert worker.is_alive() and server_requests.open_requests("s1")

    clock.now = 1020.0  # past the extended deadline 1019: silence still times out
    worker.join(5)
    assert not worker.is_alive()
    assert out["result"] == {"answers": {}, "outcome": "timed_out"}
    assert [c["reason"] for c in _cancels(frames)] == ["timeout"]
    assert server_requests.open_requests("s1") == []


def test_touch_restarts_one_requests_clock_and_ignores_unknown_and_settled_ids(wire):
    frames, clock = wire
    worker, out = _start("s1", 10.0)
    rid = server_requests.open_requests("s1")[0]["id"]

    assert server_requests.touch("srq-unknown") is False
    clock.now = 1008.0
    assert server_requests.touch(rid) is True
    clock.now = 1015.0
    ticks = clock.ticks + 3
    wait_until(lambda: clock.ticks >= ticks, what="waiter re-read its deadline")
    assert worker.is_alive()

    clock.now = 1021.0  # deadline is 1008 + 10 = 1018
    worker.join(5)
    assert not worker.is_alive()
    assert out["result"] is None
    assert [c["reason"] for c in _cancels(frames)] == ["timeout"]
    assert server_requests.touch(rid) is False


def test_away_report_does_not_extend_the_wait(wire):
    frames, clock = wire
    worker, out = _start("s1", 10.0)
    transport = _transport()

    clock.now = 1005.0
    _report(transport, clock.now, away=True)
    clock.now = 1011.0  # deadline 1010 unchanged
    worker.join(5)
    assert not worker.is_alive()
    assert out["result"] is None
    assert [c["reason"] for c in _cancels(frames)] == ["timeout"]


def test_zero_timeout_stays_immediate_and_unlimited_stays_open(wire):
    frames, clock = wire
    assert server_requests.send("clarify", "s1", {"questions": _QUESTIONS}, timeout=0) is None
    assert [c["reason"] for c in _cancels(frames)] == ["timeout"]
    assert server_requests.open_requests("s1") == []

    worker, out = _start("s2", None)
    rid = server_requests.open_requests("s2")[0]["id"]
    clock.now = 1_000_000.0
    assert server_requests.touch(rid) is False
    assert server_requests.touch_open(["s2"]) == 0
    ticks = clock.ticks + 3
    wait_until(lambda: clock.ticks >= ticks, what="waiter still waiting")
    assert worker.is_alive()

    assert server_requests.resolve_response({"id": rid, "result": {"answers": {}, "outcome": "submitted"}})
    worker.join(5)
    assert not worker.is_alive()
    assert out["result"] == {"answers": {}, "outcome": "submitted"}
    assert [c["reason"] for c in _cancels(frames)] == ["timeout"]
