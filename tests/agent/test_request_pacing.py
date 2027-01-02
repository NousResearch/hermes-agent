"""Agents on one login share its rate limit: they queue together, the user's chat first, and nobody else waits."""
import io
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


def _client(api_key):
    return SimpleNamespace(api_key=api_key, base_url="http://p/v1")


def _ticket(lane, owner, priority=pacing.BACKGROUND):
    return pacing.Ticket(lane, owner, priority, next(pacing._sequence))


def _refuse(ticket, wait=None):
    pacing._release(ticket)
    with pacing._lock:
        ticket.lane.refuse(ticket, wait, pacing.time.monotonic())


def _in_thread(work):
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread


def _started(clock, seconds):
    clock.now += seconds
    with pacing._lock:
        pacing._pump(clock.now)


def test_a_limited_lane_pauses_together_lets_the_user_first_and_leaves_other_logins_alone(clock):
    lane, other = (pacing._lane_for(_client(key), "m") for key in ("k1", "k2"))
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
    lane = pacing._lane_for(_client("k"), "m")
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
    ticket = _ticket(pacing._lane_for(agent, agent.model), 1)
    pacing._enqueue(ticket)
    _refuse(ticket, wait)


@pytest.fixture
def waiting_chat(provider, monkeypatch):
    """A chat whose first request waits out a pause of ``seconds``; ``asked`` lists the model requests that left."""
    from run_agent import AIAgent

    asked, original = [], _Provider.do_POST

    def record(handler):
        raw = handler.rfile.read(int(handler.headers["Content-Length"]))
        if b'"messages"' in raw:
            asked.append(raw.decode())
        handler.rfile = io.BytesIO(raw)
        original(handler)

    monkeypatch.setattr(_Provider, "do_POST", record)
    with patch("tools.schemas.get_tool_definitions", return_value=[]), \
            patch("tools.schemas.check_toolset_requirements", return_value={}):
        agent = AIAgent(api_key="sk-test-login", base_url=f"http://127.0.0.1:{provider.server_port}/v1", model="m1",
                        provider="custom", quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent._disable_streaming = True

    def start(seconds):
        _limit_for(agent, seconds)
        thread = _in_thread(lambda: agent.run_conversation("paint it red"))
        wait_until(lambda: any(t.owner == id(agent) for t in pacing._waiting), timeout=20)
        return agent, thread, asked

    yield start
    agent.close()


@pytest.mark.parametrize("end", ["interrupt", "close"])
def test_whatever_ends_the_turn_ends_the_wait_and_nothing_is_sent(waiting_chat, end):
    agent, thread, asked = waiting_chat(3)
    getattr(agent, end)()
    thread.join(timeout=15)
    assert not thread.is_alive() and not asked


def test_an_agent_with_a_fallback_never_waits():
    _limit_for(_agent(), 60)
    with pacing.request_turn(_agent(_has_pending_fallback=lambda: True), TurnRetryState()) as waited:
        assert waited == 0.0


def test_a_correction_typed_while_the_request_waits_replaces_it(waiting_chat):
    agent, thread, asked = waiting_chat(4)
    assert agent.redirect("paint it blue") is True
    thread.join(timeout=30)
    assert len(asked) == 1 and "paint it blue" in asked[0]


def test_a_guessed_pause_is_for_background_agents_only_and_ends_with_the_burst(clock):
    lane = pacing._lane_for(_client("k"), "m")
    for _ in range(5):  # one chat refused five times, no Retry-After
        chat = _ticket(lane, 1, pacing.USER)
        assert pacing._enqueue(chat)
        clock.now += 0.1
        _refuse(chat)
    assert pacing._enqueue(_ticket(lane, 1, pacing.USER)) and pacing._enqueue(_ticket(lane, 1, pacing.AUXILIARY))
    agent = _ticket(lane, 2)
    assert not pacing._enqueue(agent)
    assert lane.open_at - clock.now <= pacing.PAUSE_BASE_S  # the chat's retries did not stretch it
    pacing._release(agent)

    for _ in range(3):
        clock.now = lane.open_at + 0.1
        agent = _ticket(lane, 2)
        pacing._enqueue(agent)
        for other in list(lane.in_flight - {agent}):
            pacing._release(other)
        _started(clock, 0.1)
        _refuse(agent)
    assert lane.pause > pacing.PAUSE_BASE_S
    clock.now = lane.open_at + 2 * pacing.RECENT_S
    agent = _ticket(lane, 2)
    pacing._enqueue(agent)
    clock.now += 0.1
    _refuse(agent)
    assert lane.pause == pacing.PAUSE_BASE_S


def _rate_limited(retry_after=None):
    from agent.error_classifier import FailoverReason

    headers = {} if retry_after is None else {"retry-after": str(retry_after)}
    error = RuntimeError("Too many requests")
    error.status_code, error.response = 429, SimpleNamespace(status_code=429, headers=headers)
    return SimpleNamespace(retryable=True, reason=FailoverReason.rate_limit), error


@pytest.mark.parametrize("asked", [600, None])
def test_refusals_stop_being_free_once_the_provider_kept_the_call_longer_than_it_said(clock, asked):
    agent, retry = _agent(), TurnRetryState()
    classified, error = _rate_limited(asked)
    served = _ticket(pacing._lane_for(agent, agent.model), 1)
    pacing._enqueue(served)
    first, free = clock.now, 0
    for _ in range(20):
        ticket = retry.pacing_ticket = _ticket(served.lane, id(agent))
        ticket.open, ticket.started = True, clock.now
        served.lane.start(ticket, clock.now)
        clock.now += 0.1
        pacing._release(ticket)
        if not pacing.note_refusal(agent, retry, classified, error, None):
            break
        free += 1
        clock.now = served.lane.open_at + 0.1
    assert free and clock.now - first <= (asked or 0) + pacing.SPARE_MARGIN_S + 1


def test_logins_known_only_by_a_token_source_never_share_a_limit():
    from agent.command_token_source import build_command_token_provider

    def lane(api_key, **fields):
        return pacing._lane_for(SimpleNamespace(api_key=api_key, base_url="http://p/v1", **fields), "m")

    first, second = (build_command_token_provider(f"printf {who}") for who in ("a", "b"))
    assert lane(first) is lane(build_command_token_provider("printf a")) is not lane(second)
    assert lane("", _api_key_provider=first) is lane(first)  # the OpenAI client keeps its token source there
    unnamed = lambda: "token"
    assert lane(unnamed) is not lane(unnamed)  # Entra ID, Vertex: nothing says whose token it is
    agent = SimpleNamespace(api_key=unnamed, base_url="http://p/v1")
    assert pacing._lane_for(agent, "m") is pacing._lane_for(agent, "m")


def test_max_in_flight_caps_the_requests_open_to_one_provider():
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text("providers:\n  relay:\n    base_url: http://p/v1\n    max_in_flight: 2\n", encoding="utf-8")
    sent, finish, done = [], threading.Event(), []

    def call(i):
        # A nested auxiliary call to the same provider belongs to the request already counted.
        with pacing.request_turn(_agent(provider="custom:relay", model=f"m{i}"), TurnRetryState()), \
                pacing.auxiliary_turn(_client("k"), "m", "relay"):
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


@pytest.mark.parametrize("end", ["read", "close", "drop"])
def test_a_streaming_auxiliary_call_keeps_its_slot_until_the_stream_is_over(end):
    from agent import auxiliary_client
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text("providers:\n  relay:\n    base_url: http://p/v1\n    max_in_flight: 1\n", encoding="utf-8")
    client = _client("k")
    client.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **_: (c for c in ("a", "b"))))
    stream = auxiliary_client._relay_sync_stream(client, {"model": "m", "messages": [], "stream": True}, provider="relay")
    second = []
    thread = _in_thread(lambda: second.append(auxiliary_client._relay_sync_stream(
        client, {"model": "m", "messages": [], "stream": True}, provider="relay")))
    wait_until(lambda: pacing._waiting, timeout=10)
    assert next(stream) == "a" and not second
    if end == "read":
        assert list(stream) == ["b"]
    elif end == "close":
        stream.close()
    del stream
    thread.join(timeout=10)
    assert len(second) == 1
