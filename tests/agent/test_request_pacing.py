"""Agents on one login share its rate limit: they queue together, the user's chat first, and nobody else waits."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent import request_pacing as pacing
from agent.turn_retry_state import TurnRetryState
from tests.waiting import wait_until


class _Provider(BaseHTTPRequestHandler):
    """Accepts ``per_second`` requests a second, refuses the rest with a 429."""

    per_second, headers_429 = 4, {"retry-after": "1"}

    def log_message(self, *args):
        pass

    def do_GET(self):
        self._reply(200, {"data": []})

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        with self.server.lock:
            second = int(time.time())
            if second != self.server.second:
                self.server.second, self.server.used = second, 0
            self.server.used += 1
            refused = self.server.used > self.per_second
            self.server.refused += refused
        if refused:
            self._reply(429, {"error": {"message": "Rate limit reached for requests", "code": "rate_limit_exceeded"}},
                        self.headers_429)
        else:
            self._reply(200, {"id": "x", "object": "chat.completion", "created": 1, "model": "m1", "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}]})

    def _reply(self, status, body, headers=None):
        raw = json.dumps(body).encode()
        self.send_response(status)
        for name, value in {"Content-Type": "application/json", "Content-Length": str(len(raw)), **(headers or {})}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture
def provider():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Provider)
    server.lock, server.second, server.used, server.refused = threading.Lock(), 0, 0, 0
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_a_fan_out_over_the_limit_finishes_instead_of_running_out_of_attempts(provider):
    """24 agents start at once against 4 requests a second. Each has 3 attempts and every refusal says to come back
    in a second, so on their own they return together and half of them never get in."""
    from run_agent import AIAgent

    with patch("tools.schemas.get_tool_definitions", return_value=[]), \
            patch("tools.schemas.check_toolset_requirements", return_value={}):
        agents = [AIAgent(api_key="k", base_url=f"http://127.0.0.1:{provider.server_port}/v1", model="m1", provider="custom",
                          platform="subagent", quiet_mode=True, skip_context_files=True, skip_memory=True) for _ in range(24)]
    for agent in agents:
        agent._disable_streaming = True
    results = [None] * len(agents)

    def run(i):
        results[i] = agents[i].run_conversation("hi")["final_response"]

    threads = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(len(agents))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=90)
    for agent in agents:
        agent.close()
    assert results == ["done"] * len(agents)
    assert provider.refused < 2 * len(agents)


class _Clock:
    now = 1000.0

    def monotonic(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(pacing, "time", clock)
    return clock


def _ticket(lane, owner, priority=pacing.BACKGROUND):
    return pacing.Ticket(lane, owner, priority, next(pacing._sequence))


def _refuse(ticket, wait=None):
    pacing._release(ticket)
    with pacing._lock:
        ticket.lane.refuse(ticket, wait, pacing.time.monotonic())


def _started(clock, seconds):
    clock.now += seconds
    with pacing._lock:
        pacing._pump(clock.now)


def test_a_limited_lane_pauses_together_lets_the_user_first_and_leaves_other_logins_alone(clock):
    lane, other = (pacing._lane_for(key, "http://p/v1", "m") for key in ("k1", "k2"))
    first = [_ticket(lane, i) for i in range(10)]
    assert all(pacing._enqueue(t) for t in first)  # nothing refused yet: nothing waits
    _refuse(first[9], wait=20)
    for ticket in first[:9]:
        pacing._release(ticket, accepted=True)

    agents = [_ticket(lane, i) for i in range(10)]
    assert not any(pacing._enqueue(t) for t in agents)
    chat = _ticket(lane, 99, pacing.USER)
    assert not pacing._enqueue(chat)
    assert pacing._enqueue(_ticket(other, 1))

    _started(clock, 19)
    assert not chat.open and not any(t.open for t in agents)  # Retry-After is kept
    _started(clock, 1.1)
    assert chat.open and sum(t.open for t in agents) <= 1  # the chat at once, the agents one at a time
    _started(clock, 0.1)
    assert sum(t.open for t in agents) <= 1
    for _ in range(40):
        _started(clock, 10)
        for ticket in [t for t in agents if t.open]:
            pacing._release(ticket, accepted=True)
    assert all(t.granted.is_set() for t in agents)

    _started(clock, 2 * pacing.WINDOW_S)  # quiet for a while: the limit is forgotten
    assert all(pacing._enqueue(_ticket(lane, i)) for i in range(10))


def test_a_provider_that_accepts_nothing_stops_holding_agents(clock):
    """A lane must not turn a dead quota into an endless queue: after a full window each call gets its own answer."""
    lane = pacing._lane_for("k", "http://p/v1", "m")
    agents = [_ticket(lane, i) for i in range(5)]
    held_s = 0
    for ticket in agents:
        pacing._enqueue(ticket)
    while not (held_s and all(t.open for t in agents)):
        for i, ticket in enumerate(agents):
            if ticket.open:
                _refuse(ticket)
                agents[i] = _ticket(lane, i)
                pacing._enqueue(agents[i])
        _started(clock, 1)
        held_s += 1
        assert held_s < 300
    assert held_s > pacing.WINDOW_S


def _agent(**over):
    notices = []
    fields = dict(api_key="k", base_url="http://p/v1", model="m", provider="custom", platform="subagent", _delegate_depth=1,
                  _interrupt_requested=False, is_interrupted=False, _has_pending_fallback=lambda: False, notices=notices,
                  _emit_diagnostic_wait=notices.append, _adopt_nous_key_before_expiry=lambda: False)
    return SimpleNamespace(**{**fields, **over})


def _limit_for(agent, wait):
    ticket = _ticket(pacing._lane_for(agent.api_key, agent.base_url, agent.model), 1)
    pacing._enqueue(ticket)
    _refuse(ticket, wait)


def test_stop_ends_the_wait_and_an_agent_with_a_fallback_never_waits():
    _limit_for(_agent(), 60)
    with pacing.request_turn(_agent(_has_pending_fallback=lambda: True), TurnRetryState()) as waited:
        assert waited == 0.0

    agent, outcome = _agent(), []

    def wait_for_turn():
        try:
            with pacing.request_turn(agent, TurnRetryState()):
                outcome.append("sent")
        except InterruptedError:
            outcome.append("stopped")

    thread = threading.Thread(target=wait_for_turn, daemon=True)
    thread.start()
    wait_until(lambda: agent.notices, timeout=10)
    assert "asked for a pause" in agent.notices[0]
    agent._interrupt_requested = agent.is_interrupted = True
    thread.join(timeout=5)
    assert outcome == ["stopped"] and not pacing._waiting


def test_max_in_flight_caps_the_requests_open_to_one_provider():
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text("providers:\n  relay:\n    base_url: http://p/v1\n    max_in_flight: 2\n", encoding="utf-8")
    sent, finish, done = [], threading.Event(), []

    def call(i):
        # A nested auxiliary call to the same provider belongs to the request already counted.
        with pacing.request_turn(_agent(provider="custom:relay", model=f"m{i}"), TurnRetryState()), \
                pacing.auxiliary_turn(SimpleNamespace(api_key="k", base_url="http://p/v1"), "m", "relay"):
            sent.append(i)
            finish.wait(timeout=20)
        done.append(i)

    threads = [threading.Thread(target=call, args=(i,), daemon=True) for i in range(8)]
    for thread in threads:
        thread.start()
    wait_until(lambda: len(pacing._waiting) == 6, timeout=10)
    assert len(sent) == 2
    finish.set()
    for thread in threads:
        thread.join(timeout=20)
    assert len(done) == 8 and not pacing._open_per_provider
