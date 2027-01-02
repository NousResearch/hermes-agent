"""Agents on one login share its rate limit: they queue together, the user's chat first, and nobody else waits."""
import contextlib
import io
import itertools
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
    ticket.wait = wait or 0.0
    pacing._release(ticket)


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


def test_closing_a_session_ends_its_held_back_request_and_its_subagent_waiting_for_a_slot(waiting_chat):
    from agent.subagents import background
    from tui_gateway import server

    agent, thread, asked = waiting_chat(3)
    ran = []

    def dispatch(name, runner, **kw):
        return background.dispatch_async_delegation_batch(
            goals=[name], context=None, toolsets=None, role="leaf", model="m", session_key=name, delegation_id=name,
            runner=runner, max_async_children=1, **kw)
    dispatch("holder", lambda: thread.join(60) or {"results": []})  # its slot frees when the closed turn ends
    dispatch("waiting", lambda: ran.append(1) or {"results": []}, origin_ui_session_id="tab", may_wait=True)
    assert background.is_waiting("waiting")

    server._teardown_popped_session({"_sid": "tab", "agent": agent, "_run_thread": thread, "history_lock": threading.Lock(),
                                     "session_key": "tab", "history": []})
    wait_until(lambda: not thread.is_alive() and background.active_count() == 0, timeout=20)
    assert not asked and not ran


def test_an_agent_with_a_fallback_never_waits():
    _limit_for(_agent(), 60)
    with pacing.request_turn(_agent(_has_pending_fallback=lambda: True), TurnRetryState()) as turn:
        assert turn.waited == 0.0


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


@pytest.mark.parametrize("asked", [600, None])
def test_refusals_stop_being_free_once_the_provider_kept_the_call_longer_than_it_said(clock, asked):
    from agent.error_classifier import FailoverReason

    agent, retry = _agent(), TurnRetryState()
    classified = SimpleNamespace(retryable=True, reason=FailoverReason.rate_limit)
    served = _ticket(pacing._lane_for(agent, agent.model), 1)
    pacing._enqueue(served)
    first, free = clock.now, 0
    for _ in range(20):
        ticket = retry.pacing_ticket = _ticket(served.lane, id(agent))
        ticket.started = clock.now
        clock.now += 0.1
        _refuse(ticket, asked)
        if not pacing.may_requeue(agent, retry, classified):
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


def _requests_every(clock, lane, seconds, *, until, answer_s, wait=None, chat=False):
    """Twenty background agents on a login that accepts nothing; returns when the lane let all of them go."""
    agents = [_ticket(lane, i) for i in range(20)]
    for ticket in agents:
        pacing._enqueue(ticket)
    began = clock.now
    while clock.now - began < until:
        if all(t.open for t in agents):
            return clock.now - began
        if chat:
            asked = _ticket(lane, 99, pacing.USER)
            pacing._enqueue(asked)
            _refuse(asked)
        for i, ticket in enumerate(agents):
            if ticket.open and clock.now - ticket.started >= answer_s:
                _refuse(ticket, wait)
                agents[i] = _ticket(lane, i)
                pacing._enqueue(agents[i])
            elif not ticket.open:
                pacing._poll(ticket)
        clock.now += seconds
    return None


@pytest.mark.parametrize("refusals", [dict(answer_s=6), dict(answer_s=0, chat=True), dict(answer_s=0, wait=250)],
                         ids=["slow-refusals", "a-retrying-chat", "long-retry-after"])
def test_a_used_up_login_is_given_up_however_its_refusals_arrive(clock, refusals):
    lane = pacing._lane_for(_client("k"), "m")
    first = _ticket(lane, 0, pacing.USER if refusals.get("chat") else pacing.BACKGROUND)
    pacing._enqueue(first)
    _refuse(first, refusals.get("wait"))
    given_up = _requests_every(clock, lane, 1, until=900, **refusals)
    assert given_up is not None and given_up <= (610 if refusals.get("wait") else 180)

    clock.now += 2 * 3600  # it expires like any other lane, and the next pause counts again
    for ticket in list(lane.in_flight):
        pacing._release(ticket)
    first = _ticket(lane, 0)
    pacing._enqueue(first)
    _refuse(first, 10)
    assert not pacing._enqueue(_ticket(lane, 1))


_LIMIT = {"code": "rate_limit_exceeded", "message": "Rate limit reached for requests"}


def _ask(path, reply, *, model="m"):
    """Send one call of ``path`` that the provider answers with ``reply``; returns its lane."""
    import asyncio

    from agent import auxiliary_client
    from agent.iteration_summary import managed_summary_call

    async def answer(**_):
        return reply

    if path == "agent":
        owner = _agent()
        with pacing.request_turn(owner, TurnRetryState()) as turn:
            turn.reply = reply
    elif path == "summary":
        owner = _agent(api_mode="chat_completions", session_id="s")
        managed_summary_call(owner, "r", {"model": model, "messages": []}, lambda _request: reply, retry_count=0)
    else:
        create = answer if path == "async" else lambda **_: reply
        owner = _client("k")
        owner.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
        call = getattr(auxiliary_client, {"sync": "_relay_sync_completion", "async": "_relay_async_completion",
                                          "stream": "_relay_sync_stream"}[path])
        sent = call(owner, {"model": model, "messages": []}, provider="custom")
        if path == "async":
            asyncio.run(sent)
    return pacing._lane_for(owner, model)


@pytest.mark.parametrize("path", ["agent", "summary", "sync", "async", "stream"])
def test_a_refusal_inside_a_successful_reply_is_a_refusal(path):
    answer = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="hi", role="assistant", tool_calls=None),
                                                      finish_reason="stop")], usage=None, model="m", error=None)
    lane = pacing._lane_for(_client("k"), "m")
    for _ in range(2):
        refused = SimpleNamespace(choices=None, usage=None, model="m", error=dict(_LIMIT))
        assert _ask(path, refused) is lane and lane.last_refusal
    _ask("stream", iter(["a chunk nobody read yet"]))
    assert lane.streak
    _ask(path, answer)
    assert lane.streak == 0


def test_a_failed_responses_reply_is_a_refusal_too():
    for _ in range(2):
        lane = _ask("agent", SimpleNamespace(status="failed", output=[], error=dict(_LIMIT)))
    assert lane.streak == 2


def _http_429(retry_after=None):
    error = RuntimeError("Too many requests")
    error.status_code = 429
    error.response = SimpleNamespace(status_code=429, headers={"retry-after": str(retry_after)} if retry_after else {})
    return error


def test_the_next_agent_hears_of_a_refusal_before_it_may_go(clock):
    agent = _agent()
    lane = pacing._lane_for(agent, agent.model)
    first = _ticket(lane, 1)
    pacing._enqueue(first)
    _refuse(first)
    clock.now += pacing.PAUSE_BASE_S + 0.1
    second = _ticket(lane, 2)
    with pytest.raises(RuntimeError), pacing.request_turn(agent, TurnRetryState()):  # the one probe of a silent lane
        assert not pacing._enqueue(second)
        raise _http_429(30)
    assert not second.open


def test_queueing_again_for_free_leaves_the_only_key_usable(provider, monkeypatch):
    from run_agent import AIAgent

    monkeypatch.setattr(_Provider, "headers_429", {})
    monkeypatch.setattr(pacing, "PAUSE_BASE_S", 0.1)
    answers = iter([429, 429, 200])

    def answer(handler):
        raw = handler.rfile.read(int(handler.headers["Content-Length"]))
        if b'"messages"' not in raw or next(answers) == 200:
            handler._reply(200, {"id": "x", "object": "chat.completion", "created": 1, "model": "m1", "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}]})
        else:
            handler._reply(429, {"error": dict(_LIMIT)})

    monkeypatch.setattr(_Provider, "do_POST", answer)
    with patch("tools.schemas.get_tool_definitions", return_value=[]), \
            patch("tools.schemas.check_toolset_requirements", return_value={}):
        agent = AIAgent(api_key="sk-only", base_url=f"http://127.0.0.1:{provider.server_port}/v1", model="m1", provider="custom",
                        platform="subagent", quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent._disable_streaming = True
    judged = []
    agent._recover_with_credential_pool = lambda **kw: judged.append(kw) or (False, True)
    pacing._enqueue(_ticket(pacing._lane_for(agent, "m1"), 1))  # another agent on the key is being served
    assert agent.run_conversation("hi")["final_response"] == "done"
    agent.close()
    assert judged == []


def test_a_soft_failure_that_queues_again_leaves_the_only_key_usable():
    from agent.turn_response_check import retry_invalid_response

    judged, retry = [], TurnRetryState()
    agent = _agent(api_mode="codex_responses", _invoke_api_request_error_hook=lambda **_: None,
                   _extract_api_error_context=lambda _error: {}, thinking_callback=None,
                   _recover_with_credential_pool=lambda **kw: judged.append(kw) or (False, True))
    pacing._enqueue(_ticket(pacing._lane_for(agent, "m"), 1))  # another agent on the key is being served
    refused = SimpleNamespace(status="failed", output=[], error=dict(_LIMIT))
    with pacing.request_turn(agent, retry) as turn:
        turn.reply = refused
    verdict = retry_invalid_response(
        agent, response=refused, error_details=["failed"], _retry=retry, thinking_spinner=None, messages=[], api_kwargs=None,
        conversation_history=None, retry_count=0, max_retries=3, compression_attempts=0, api_call_count=1, api_request_id="r",
        api_start_time=0.0, api_duration=0.1, effective_task_id="t", turn_id="turn")
    assert (verdict.action, verdict.retry_count, judged) == ("continue", 0, [])


def test_a_waiting_agent_reports_well_inside_the_shortest_child_timeout(clock):
    reported = []
    agent = _agent(_emit_diagnostic_wait=lambda _text: reported.append(clock.now))
    _limit_for(agent, 300)
    ticket = _ticket(pacing._lane_for(agent, "m"), id(agent))
    ticket.granted = SimpleNamespace(wait=lambda seconds: setattr(clock, "now", clock.now + seconds), set=lambda: None)
    pacing._enqueue(ticket)
    pacing._wait_turn(agent, ticket)
    assert max(b - a for a, b in itertools.pairwise(reported)) < 20


def test_a_cancelled_summary_stops_waiting_at_once():
    from agent.auxiliary_client import AuxiliaryExplicitCancellation, aux_interrupt_protection

    _limit_for(_agent(), 4)
    cancelled, outcome = threading.Event(), []

    def summarize():
        with aux_interrupt_protection(cancel_event=cancelled):
            try:
                with pacing.auxiliary_turn(_client("k"), "m", "custom"):
                    outcome.append("sent")
            except AuxiliaryExplicitCancellation:
                outcome.append("cancelled")

    thread = _in_thread(summarize)
    wait_until(lambda: pacing._waiting, timeout=10)
    cancelled.set()
    thread.join(timeout=2)
    assert outcome == ["cancelled"] and not pacing._waiting


def _openai(message, body, *, status=None, headers=None):
    import httpx
    import openai

    request = httpx.Request("POST", "https://x/v1")
    if status is None:  # an error event inside a stream
        return openai.APIError(message, request=request, body=body)
    # The SDK puts the whole body into the exception text.
    return openai.RateLimitError(f"Error code: {status} - {{'error': {body}}}", response=httpx.Response(status, headers=headers, json={"error": body}, request=request), body=body)


def _google(message, quota_id=None):
    body = {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": message}
    if quota_id:
        body["details"] = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [{"quotaId": quota_id, "quotaValue": "50"}]}]
    return _openai(message, body, status=429)


def _anthropic(status):
    error = RuntimeError("Number of request tokens has exceeded your per-minute rate limit.")
    error.status_code = status
    error.body = {"type": "error", "error": {"type": "rate_limit_error", "message": str(error)}}
    return error


def _bedrock():
    error = RuntimeError("An error occurred (ThrottlingException) when calling the Converse operation: Too many requests")
    error.response = {"Error": {"Code": "ThrottlingException", "Message": "Too many requests"},
                      "ResponseMetadata": {"HTTPStatusCode": 429}}
    return error


_EXHAUSTED = "Resource has been exhausted (e.g. check quota)."


@pytest.mark.parametrize(("error", "provider", "wait"), [
    pytest.param(lambda: _openai("slow down", {"message": "slow down"}, status=429), "openai", 0, id="openai-429"),
    pytest.param(lambda: _openai("slow down", None, status=429, headers={"retry-after": "7"}), "openai", 7, id="retry-after"),
    pytest.param(lambda: _openai("slow down", None, status=429, headers={"retry-after": "7200"}), "openai", None, id="retry-after-hours"),
    pytest.param(lambda: _google(_EXHAUSTED), "gemini", 0, id="gemini"),
    pytest.param(lambda: _google(_EXHAUSTED, "GenerateRequestsPerMinutePerProjectPerModel"), "gemini", 0, id="gemini-per-minute"),
    pytest.param(lambda: _google(_EXHAUSTED, "GenerateRequestsPerDayPerProjectPerModel"), "gemini", None, id="gemini-per-day"),
    pytest.param(lambda: _google("Quota exceeded for quota metric 'Generate Content API requests per day'"), "gemini", None,
                 id="gemini-per-day-without-details"),
    pytest.param(lambda: _openai("Rate limit exceeded", {"code": "rate_limit_exceeded", "message": "Rate limit exceeded"}),
                 "openai", 0, id="inside-a-stream"),
    pytest.param(lambda: _openai("Resource exhausted", {"code": "resource_exhausted", "message": "Resource exhausted"}),
                 "openai", 0, id="resource-exhausted-without-status"),
    pytest.param(lambda: type("RateLimitError", (Exception,), {})("slow down"), "copilot", 0, id="class-name-only"),
    pytest.param(lambda: _anthropic(429), "anthropic", 0, id="anthropic"),
    pytest.param(lambda: _anthropic(200), "anthropic", 0, id="anthropic-inside-a-stream"),
    pytest.param(_bedrock, "bedrock", 0, id="bedrock"),
    pytest.param(lambda: _openai("Your account has reached its usage limit. Please try again later.", {
        "message": "Your account has reached its usage limit. Please try again later.", "type": "rate_limit_error"}, status=429), "openai", None, id="spent-plan"),
    pytest.param(lambda: _openai("You've hit your weekly limit. Please try again later.", {
        "message": "You've hit your weekly limit. Please try again later."}, status=429), "openai", None, id="spent-week"),
])
def test_the_lane_and_the_classifier_agree_on_a_limit_for_the_rate(monkeypatch, error, provider, wait):
    asked = []
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_error_classification", lambda **kw: asked.append(kw))
    agent, retry, failure = _agent(provider=provider), TurnRetryState(), error()
    with pytest.raises(type(failure)), pacing.request_turn(agent, retry):
        raise failure
    assert retry.pacing_ticket.wait == (None if wait is None else pytest.approx(wait, abs=1))
    assert not asked  # plugins classify a failed request once, for the agent


@pytest.mark.parametrize("refused", [True, False])
def test_a_mixture_over_the_codex_wire_counts_on_its_real_login(refused):
    from agent import auxiliary_client as aux
    from agent.auxiliary_stream_recovery import _open

    answer = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="hi"))])

    def create(**_):
        if refused:
            raise _http_429(20)
        return answer

    client = object.__new__(aux.CodexAuxiliaryClient)
    client.api_key, client.base_url = "k", "http://p/v1"
    client.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
    lane = pacing._lane_for(client, "m")
    first = _ticket(lane, 1)
    pacing._enqueue(first)
    _refuse(first)
    outcome = pytest.raises(RuntimeError) if refused else contextlib.nullcontext()
    with outcome:
        assert _open(aux, client, {"model": "m"}, SimpleNamespace(request_provider="openai-codex"), "moa_aggregator") is answer
    assert (lane.asked_until > 0, lane.streak > 0) == (refused, refused)
