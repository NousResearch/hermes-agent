"""Prompt-cache warming (agent/prompt_cache_lifecycle/, port of earendil-works/pi#9668).

The timer callback is invoked directly after the armed timer is cancelled, so no test sleeps.
"""

import json
import logging
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import agent.prompt_cache_lifecycle as pcw

_OPUS = SimpleNamespace(  # claude-opus-4-7 official rates, $/M
    input_cost_per_million=5, output_cost_per_million=25,
    cache_read_cost_per_million=0.5, cache_write_cost_per_million=6.25,
)


class _Usage:
    def __init__(self, inp, out, read, write):
        self.input_tokens, self.output_tokens = inp, out
        self.cache_read_input_tokens, self.cache_creation_input_tokens = read, write


class _Client:
    def __init__(self):
        self.calls = []
        self.options = None
        self.messages = SimpleNamespace(create=self._create)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    @staticmethod
    def effective_output_cap(*, max_tokens=None, max_completion_tokens=None, **_):
        return max_completion_tokens or max_tokens  # an SDK-shaped double: sends the cap it is given

    def with_options(self, **kw):
        self.options = kw
        return self

    def _create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(usage=_Usage(3, 1, 119_997, 0), content=[], stop_reason="max_tokens")


def _agent(**over):
    base = dict(
        api_mode="anthropic_messages", _use_prompt_caching=True, _cache_disabled=False, _cache_ttl="5m",
        _interrupt_requested=False, _anthropic_client=_Client(),
        model="claude-opus-4-7", provider="anthropic", base_url="https://api.anthropic.com", api_key="",
        session_api_calls=7, session_prompt_tokens=0, session_completion_tokens=0, session_total_tokens=0,
        session_input_tokens=0, session_output_tokens=0, session_cache_read_tokens=0,
        session_cache_write_tokens=0, session_reasoning_tokens=0, session_estimated_cost_usd=0.0, _session_db=None, session_id="s",
        log_prefix="",
    )
    base.update(over)
    return SimpleNamespace(**base)


def _request():
    return {
        "model": "claude-opus-4-7", "max_tokens": 8192, "stream": True, "thinking": {"type": "adaptive"},
        "system": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}],
        "tools": [{"name": "terminal", "input_schema": {"type": "object"}}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}],
    }


_RESPONSE = SimpleNamespace(usage=_Usage(50, 30, 0, 119_950))


@pytest.fixture
def priced(monkeypatch):
    """The route is priced at ``_OPUS`` both for the decision and for the estimator that bills it."""
    from decimal import Decimal

    from agent.usage_pricing import PricingEntry

    entry = PricingEntry(**{k: Decimal(str(v)) for k, v in vars(_OPUS).items()}, source="official_docs_snapshot")
    monkeypatch.setattr("agent.usage_pricing.get_pricing_entry", lambda *a, **k: entry)
    monkeypatch.setattr(pcw.PromptCacheWarmer, "_pricing", lambda self: _OPUS)


def _arm(agent, request=None, response=_RESPONSE, *, sent_at=None):
    """What the loop does per response: fold it into the shared prompt-cache clock (stamped with
    the request's send time), then arm the warmer, which reads its deadline from that clock."""
    from agent.prompt_cache_clock import attempt_facts, record_cache_response
    from agent.usage_pricing import normalize_usage

    request = _request() if request is None else request
    attempt = attempt_facts(request)
    if sent_at is not None:
        attempt["sent_at"] = sent_at
    agent._prompt_cache_attempt = attempt
    record_cache_response(agent, normalize_usage(response.usage, provider=agent.provider, api_mode=agent.api_mode),
                          model=agent.model, provider=agent.provider, base_url=agent.base_url, api_mode=agent.api_mode)
    return pcw.get_prompt_cache_warmer(agent).start(request, response)


def _fire(warmer):
    """Simulate the armed timer expiring: cancel the real one, run its callback inline."""
    run = warmer._run
    assert run is not None and run.timer is not None, warmer.status
    run.timer.cancel()
    warmer._refresh(run)


def test_replay_is_the_original_request_capped_at_one_token(priced):
    agent = _agent()
    warmer = pcw.get_prompt_cache_warmer(agent)
    request = _request()
    assert _arm(agent, request, _RESPONSE) is None
    assert warmer.status["state"] == "scheduled"
    # The loop redecorates message dicts in place before the next request; the replay must
    # still send what wrote the cache entry.
    request["messages"][0]["content"][0].pop("cache_control")

    _fire(warmer)

    client = agent._anthropic_client
    assert client.options == {"max_retries": 0, "timeout": pcw.WARM_REQUEST_TIMEOUT_S}
    (sent,) = client.calls
    assert sent["max_tokens"] == 1 and "stream" not in sent
    assert sent["system"] == _request()["system"] and sent["tools"] == _request()["tools"]
    assert sent["messages"] == _request()["messages"], "replay must carry the original cache markers"
    # Accounted as tokens + dollars, never as a conversation request (that counter is the
    # warmer's own currency token, so bumping it would end warming after one refresh).
    assert agent.session_cache_read_tokens == 119_997 and agent.session_cache_warm_calls == 1
    assert agent.session_api_calls == 7
    assert agent.session_estimated_cost_usd == pytest.approx(119_997 * 0.5e-6 + 3 * 5e-6 + 25e-6)
    assert warmer.status["state"] == "scheduled" and warmer.status["warm_count"] == 1


def test_turn_end_stops_warming_and_a_run_never_outspends_the_miss_it_prevents(priced):
    """A cancelled run sends nothing more, and a run stops at its budget of keep-alives, never
    paying more than the one cache write it prevents."""
    agent = _agent()
    warmer = pcw.get_prompt_cache_warmer(agent)
    _arm(agent, _request(), _RESPONSE)
    pcw.cancel_prompt_cache_warming(agent, "agent run settled")
    assert warmer._run is None and warmer.status["reason"] == "agent run settled"

    _arm(agent, _request(), _RESPONSE)
    d = pcw.evaluate_economics(_OPUS, 120_000)  # _RESPONSE's prompt size
    affordable = int(d.miss_cost // d.warm_cost)
    for _ in range(affordable + 3):
        if warmer._run is None:
            break
        _fire(warmer)
    assert len(agent._anthropic_client.calls) == min(affordable, pcw.WARM_BUDGET)
    assert warmer.status["reason"] == "warm budget spent"
    assert agent.session_estimated_cost_usd <= d.miss_cost


@pytest.mark.parametrize("mutate, reason", [
    (lambda a, r: setattr(a, "_skip_prompt_cache_warming", True), "the parent agent keeps this prefix warm"),
    (lambda a, r: setattr(a, "api_mode", "codex_responses"), "only Anthropic Messages and Chat Completions requests are warmed"),
    (lambda a, r: r.update(thinking={"type": "enabled", "budget_tokens": 2048}), "request cannot be replayed safely (budget thinking)"),
    (lambda a, r: (r.pop("system"), r["messages"][0].update(content="hi")), "request carries no cache markers"),
    (lambda a, r: r.update(_moa_prepared_request={}), "MoA requests are not replayable"),
])
def test_requests_that_cannot_be_warmed_arm_nothing(priced, mutate, reason):
    agent, request = _agent(), _request()
    mutate(agent, request)
    warmer = pcw.get_prompt_cache_warmer(agent)
    assert _arm(agent, request, _RESPONSE) == reason
    assert warmer._run is None and agent._anthropic_client.calls == []


def test_unpriced_routes_and_uncacheable_prefixes_never_pay_for_a_refresh(monkeypatch):
    monkeypatch.setattr(pcw.PromptCacheWarmer, "_pricing", lambda self: None)
    assert _arm(_agent(), _request(), _RESPONSE) == "cache economics unavailable"
    monkeypatch.setattr(pcw.PromptCacheWarmer, "_pricing", lambda self: _OPUS)
    assert _arm(_agent(), _request(), SimpleNamespace(usage=_Usage(30, 30, 0, 900))) == "cache economics unavailable"
    # The pure economics: a read that costs less than the rewrite it prevents is sent.
    d = pcw.evaluate_economics(_OPUS, 100_000)
    assert (round(d.warm_cost, 4), round(d.miss_cost, 4), d.action) == (0.05, 0.575, "warm")


def test_a_new_real_request_or_a_changed_conversation_stops_the_run(priced):
    agent = _agent()
    warmer = pcw.get_prompt_cache_warmer(agent)
    _arm(agent, _request(), _RESPONSE)
    assert warmer._run is not None and warmer._run.timer is not None
    armed = warmer._run.timer
    pcw.cancel_prompt_cache_warming(agent, "new request in flight")
    armed.join(2)
    assert not armed.is_alive() and warmer.status["reason"] == "new request in flight"

    _arm(agent, _request(), _RESPONSE)
    agent.session_api_calls += 1  # another response landed: this entry is no longer the live prefix
    _fire(warmer)
    assert agent._anthropic_client.calls == [] and warmer.status["reason"] == "conversation context changed"


def test_timer_delay_keeps_a_ten_second_margin():
    assert pcw.cache_warming_delay_s(300) == 250 and pcw.cache_warming_delay_s(3600) == 3000
    assert pcw.cache_warming_delay_s(12) == 2 and pcw.cache_warming_delay_s(10) is None


def test_chat_completions_gateway_is_warmed_on_the_tier_it_keeps(priced, tmp_path, monkeypatch):
    """A Claude request through a Chat Completions gateway (Nous Portal, OpenRouter) is replayed on
    that wire on the ``1h`` schedule it asked for: the Portal keeps 1h like Anthropic."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = _agent(api_mode="chat_completions", provider="nous", _cache_ttl="1h", client=_Client())
    request = {
        "model": "anthropic/claude-opus-5.5", "max_tokens": 8192, "stream": True,
        "stream_options": {"include_usage": True}, "extra_body": {"reasoning": {"effort": "medium"}},
        "messages": [{"role": "system", "content": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}],
    }
    warmer = pcw.get_prompt_cache_warmer(agent)
    assert _arm(agent, request, _RESPONSE) is None
    assert warmer._run.ttl_s == 3600
    _fire(warmer)
    (sent,) = agent.client.calls
    assert sent["max_tokens"] == 1 and "stream" not in sent and "stream_options" not in sent
    assert sent["messages"] == request["messages"] and sent["extra_body"] == request["extra_body"]
    assert sent["extra_headers"]["X-OpenRouter-Cache"] == "false"  # a response-cache hit refreshes nothing


def test_warming_needs_no_config_and_slow_responses_refresh_sooner(priced, tmp_path, monkeypatch):
    """With an empty config.yaml warming arms by default, and a response that took 200 s to
    finish refreshes 200 s sooner: the entry's lifetime started when the request was sent."""
    import time as _time

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("{}\n")
    agent = _agent()
    warmer = pcw.get_prompt_cache_warmer(agent)
    sent = _time.time() - 200
    assert _arm(agent, _request(), _RESPONSE, sent_at=sent) is None
    assert warmer._run.next_warm_at == pytest.approx(sent + pcw.cache_warming_delay_s(300), rel=0, abs=0.5)
    warmer.cancel("done")
    assert _arm(agent, _request(), _RESPONSE, sent_at=_time.time() - 400) == "cache window not guaranteed warm"


@contextmanager
def _chat_completions_stub(usage):
    """A local Chat Completions endpoint that answers every request with ``usage``, driven
    through the real OpenAI client (the warmer reads what the SDK parses, not a fake object)."""
    from openai import OpenAI

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append(body)
            data = json.dumps({
                "id": "r", "object": "chat.completion", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "x"}, "finish_reason": "length"}],
                "usage": usage,
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.requests = []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    client = OpenAI(api_key="local-stub", base_url=f"http://127.0.0.1:{srv.server_port}/v1")
    try:
        yield client, srv.requests
    finally:
        client.close()
        srv.shutdown()
        srv.server_close()


def _cc_usage(read, write, uncached):
    """OpenAI-shaped totals plus the Anthropic fields a Claude gateway passes through (the
    agent fixture is ``provider=anthropic``, which normalizes on the Anthropic fields)."""
    return {
        "prompt_tokens": read + write + uncached, "completion_tokens": 1,
        "total_tokens": read + write + uncached + 1,
        "prompt_tokens_details": {"cached_tokens": read, "cache_write_tokens": write},
        "input_tokens": uncached, "output_tokens": 1,
        "cache_read_input_tokens": read, "cache_creation_input_tokens": write,
    }


def _cc_agent(client):
    return _agent(api_mode="chat_completions", client=client, _anthropic_client=None)


def _cc_request():
    return {"model": "claude-opus-4-7", "max_tokens": 100,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}]}


def test_a_refresh_that_misses_the_cache_stops_warming_and_says_why(priced, caplog):
    """Refreshes billed as a cache WRITE twice in a row (entry already gone, or the replay re-wrote it)
    end the run: every further refresh would pay write prices, not the cheap read assumed."""
    with _chat_completions_stub(_cc_usage(read=0, write=120_000, uncached=0)) as (client, requests):
        agent = _cc_agent(client)
        warmer = pcw.get_prompt_cache_warmer(agent)
        assert _arm(agent, _cc_request(), _RESPONSE) is None
        with caplog.at_level(logging.INFO, logger=pcw.warmer.__name__):
            _fire(warmer)  # one real miss is retried
            _fire(warmer)
        assert warmer._run is None and len(requests) == 2
    reason = warmer.status["reason"]
    assert reason.startswith("cache refresh missed (read=0, write=120000")
    assert agent.session_cache_write_tokens == 240_000  # both misses are still accounted
    assert any("prompt cache warming stopped: cache refresh missed" in r.getMessage()
               and r.levelno == logging.INFO for r in caplog.records)


def test_the_spend_cap_counts_what_refreshes_were_billed_not_an_assumed_read(priced):
    """Refreshes that hit but bill a large uncached tail cost far more than ``prompt * read``;
    the cap stops the run once their summed estimated cost would pass the miss they prevent."""
    with _chat_completions_stub(_cc_usage(read=60_000, write=0, uncached=60_000)) as (client, requests):
        agent = _cc_agent(client)
        warmer = pcw.get_prompt_cache_warmer(agent)
        assert _arm(agent, _cc_request(), _RESPONSE) is None
        for _ in range(12):
            if warmer._run is None:
                break
            _fire(warmer)
        d = pcw.evaluate_economics(_OPUS, 120_000)
        billed = agent.session_estimated_cost_usd
        assert len(requests) == 2, "two refreshes at ~$0.33 each, not the 11 an assumed $0.06 read allows"
        assert billed + d.warm_cost > d.miss_cost >= billed
    assert warmer.status["reason"] == "refreshes would cost more than the cache write they prevent"


def test_every_stop_reason_is_logged_once_at_info(priced, caplog):
    agent = _agent(api_mode="codex_responses")
    with caplog.at_level(logging.INFO, logger=pcw.warmer.__name__):
        for _ in range(3):
            _arm(agent, _request(), _RESPONSE)
    stops = [r for r in caplog.records if "prompt cache warming stopped" in r.getMessage()]
    assert len(stops) == 1 and stops[0].levelno == logging.INFO
    assert "only Anthropic Messages and Chat Completions" in stops[0].getMessage()


def test_an_uncached_tail_is_priced_at_the_input_rate(priced):
    """A refresh re-sends the tail past the last cache marker at the full input rate: a request
    with a small cached prefix and a large tail costs more to refresh than the miss it prevents."""
    d = pcw.evaluate_economics(_OPUS, 10_000, 110_000)
    assert d.warm_cost == pytest.approx(10_000 * 0.5e-6 + 110_000 * 5e-6 + 25e-6) and d.action == "stop"
    assert (_arm(_agent(), _request(), SimpleNamespace(usage=_Usage(110_000, 30, 10_000, 0)))
            == "refreshes would cost more than the cache write they prevent")


def _rotating_agent(rotate):
    booked = []
    agent = _agent(_session_db=SimpleNamespace(queue_token_counts=lambda sid, **kw: booked.append((sid, kw))))
    client = agent._anthropic_client
    real_create = client._create

    def _create_then_rotate(**kw):
        rotate(agent)
        return real_create(**kw)

    client.messages = SimpleNamespace(create=_create_then_rotate)
    return agent, booked


def _compress(agent):  # compression.in_place: false rotates the id, keeps the running counters
    agent.session_id = "s-after-compression"


def _new_session(agent):  # reset_session_state: a fresh session's counters start at zero, a new epoch
    agent.session_id, agent.session_api_calls = "s-new", 0
    agent._session_reset_epoch = getattr(agent, "_session_reset_epoch", 0) + 1


@pytest.mark.parametrize("rotate, totals_include_refresh", [(_compress, True), (_new_session, False)])
def test_a_refresh_in_flight_when_the_session_rotates_is_booked_where_it_was_sent(priced, rotate, totals_include_refresh):
    """The session can rotate while the timer thread waits for the reply: the state.db row goes
    to the session that sent it. Compression keeps the agent's running totals, so they still
    count the refresh; a reset (new session) zeroed them, so they do not."""
    agent, booked = _rotating_agent(rotate)
    warmer = pcw.get_prompt_cache_warmer(agent)
    assert _arm(agent, _request(), _RESPONSE) is None
    _fire(warmer)
    ((sid, kw),) = booked
    assert sid == "s" and kw["task"] == "cache_warm" and kw["cache_read_tokens"] == 119_997
    assert (agent.session_cache_read_tokens == 119_997) is totals_include_refresh


def _one_hour_request():
    request = _request()
    for block in (request["system"][0], request["messages"][0]["content"][0]):
        block["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
    return request


def test_warming_follows_the_shared_clock_and_never_warms_without_a_guarantee(priced):
    """The clock is the only lifetime source: no window (nothing folded, or the cache moved) arms
    nothing, whatever ``_cache_ttl`` says; native Anthropic's 1h tier is refreshed shortly before ITS
    guaranteed end. (Changed by ruling 1: a gateway's marked 1h ask is Anthropic spec and trusted, see
    ``test_prompt_cache_rulings.py``.)"""
    from agent.prompt_cache_clock import cache_window

    agent = _agent()
    assert pcw.get_prompt_cache_warmer(agent).start(_request(), _RESPONSE) == "cache window not guaranteed warm"

    native = _agent(_cache_ttl="1h")
    assert _arm(native, _one_hour_request()) is None
    window = cache_window(native)
    assert window.tier == "1h"
    assert native._prompt_cache_warmer._run.next_warm_at == pytest.approx(window.guaranteed_until - (3600 - pcw.cache_warming_delay_s(3600)), rel=0, abs=0.5)


def test_a_refresh_moves_the_clock_and_the_next_one_is_due_from_its_new_deadline(priced):
    """A keep-alive read restarts the entry: it is folded into the shared clock (so /context and
    every other consumer see the refreshed window) and its token row carries the clock column."""
    import time as _time

    from agent.prompt_cache_clock import cache_window

    booked = []
    agent = _agent(_session_db=SimpleNamespace(queue_token_counts=lambda sid, **kw: booked.append(kw)))
    warmer = pcw.get_prompt_cache_warmer(agent)
    assert _arm(agent, sent_at=_time.time() - 200) is None
    before = cache_window(agent).guaranteed_until
    _fire(warmer)
    after = cache_window(agent)
    assert after.guaranteed_until > before + 150 and after.confidence != "unknown"
    assert warmer._run.next_warm_at == pytest.approx(after.guaranteed_until - 50, rel=0, abs=0.5)
    (row,) = booked
    assert row["task"] == "cache_warm" and json.loads(row["prompt_cache_clock"])["read_tokens"] == 119_997


def _openrouter_agent():
    from run_agent import AIAgent

    return AIAgent(provider="openrouter", model="anthropic/claude-fable-5.2", api_mode="chat_completions",
                   api_key="fixture", base_url="https://openrouter.ai/api/v1", enabled_toolsets=[], quiet_mode=True,
                   skip_memory=True, skip_context_files=True, save_trajectories=False)


@pytest.mark.parametrize("mode,in_flight", [("stream", False), ("stream", True), ("plain", False), ("retry", False)])
def test_openrouter_claude_refresh_matches_the_actual_chat_dispatch(priced, monkeypatch, mode, in_flight):
    """#167667: stream is decided after the in-flight snapshot. Switching it on replay can
    cost the entire conversation prefix even with byte-identical signed reasoning."""
    import httpx

    from agent.prompt_cache_clock import record_attempt_sent, record_cache_response
    from agent.turn_api_call import perform_api_call
    from agent.usage_pricing import normalize_usage

    sent = []

    def serve(_transport, request):
        body = json.loads(request.content)
        sent.append(body)
        if mode == "retry" and body.get("stream") and body["max_tokens"] != 1:
            # A 5xx before the first delta can succeed on a plain retry within the same attempt.
            return httpx.Response(500, headers={"x-should-retry": "false"}, json={"error": {"message": "failed"}})
        common = dict(id="gen-example", provider="Anthropic", model=body["model"], created=1)
        usage = _cc_usage(6940, 0, 2)
        if body.get("stream"):
            # OpenRouter names the upstream on a delta and can report usage in a choices-free trailer.
            first = dict(common, object="chat.completion.chunk", choices=[
                dict(index=0, delta={"role": "assistant", "content": "x"}, finish_reason="length")])
            last = dict(common, object="chat.completion.chunk", choices=[], usage=usage)
            last.pop("provider")
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  text=f"data: {json.dumps(first)}\n\ndata: {json.dumps(last)}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json=dict(common, object="chat.completion", usage=usage, choices=[
            dict(index=0, message={"role": "assistant", "content": "x"}, finish_reason="length")]))

    agent = _openrouter_agent()
    agent._disable_streaming = mode == "plain"
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", serve)
    warmer = pcw.get_prompt_cache_warmer(agent)
    request = dict(model=agent.model, max_tokens=2048, verbosity="xhigh", extra_body={"provider": {"only": ["Anthropic"]}},
                   messages=[{"role": "user", "content": "prompt " * 3000},
                             {"role": "assistant", "content": "ok", "reasoning_details": [
                                 {"type": "reasoning.text", "text": "thought", "signature": "opaque"}]},
                             *_cc_request()["messages"]])
    try:
        record_attempt_sent(agent, request)
        assert warmer.start_in_flight(request) is None
        response = perform_api_call(
            agent, api_kwargs=request, _original_api_kwargs=request, _llm_middleware_trace=[],
            _moa_prepared_request=None, _retry=SimpleNamespace(), thinking_spinner=None,
            retry_count=0, api_call_count=1, api_request_id="fixture", effective_task_id=None,
            turn_id="fixture", interrupted=False,
        ).response
        if not in_flight:
            usage = normalize_usage(response.usage, provider=agent.provider, api_mode=agent.api_mode)
            record_cache_response(agent, usage, model=agent.model, provider=agent.provider,
                                  base_url=agent.base_url, api_mode=agent.api_mode)
            assert warmer.start(request, response) is None
        _fire(warmer)
        if mode == "retry":
            assert sent.pop(0)["stream"]
        original, replay = sent
        assert original.get("stream", False) is (mode == "stream")
        assert replay == {**original, "max_tokens": 1}
        assert agent.session_cache_read_tokens == 6940 and agent.session_cache_warm_calls == 1
        assert agent._prompt_cache_clock.upstream == "Anthropic"
    finally:
        warmer.cancel()
        agent.close()


@pytest.mark.parametrize("tool,read,write", [(True, 6947, 389), (False, 20503, 229087)])
def test_shorter_replay_cannot_renew_or_refund_the_original_prefix(priced, caplog, tool, read, write):
    """Both the apparent hit and the expensive partial miss in #167667 covered a shorter prompt."""
    agent = _agent(api_mode="chat_completions", provider="openrouter", model="anthropic/claude-fable-5.2",
                   base_url="https://openrouter.ai/api/v1", client=_Client(), _executing_tools=tool)
    warmer = pcw.get_prompt_cache_warmer(agent)
    request = dict(_cc_request(), model=agent.model)
    response = SimpleNamespace(usage=_cc_usage(6947, 682, 2) if tool else _cc_usage(327256, 11849, 2))
    agent.client.chat.completions.create = lambda **kw: SimpleNamespace(usage=_cc_usage(read, write, 2))
    assert _arm(agent, request, response) is None
    clock, run = agent._prompt_cache_clock, warmer._run
    with caplog.at_level(logging.INFO, logger=pcw.warmer.__name__):
        _fire(warmer)
    assert agent._prompt_cache_clock is clock
    assert warmer._run is None
    spent = run.tool_spent_usd if tool else run.budget.spent_usd
    assert spent == pytest.approx(agent.session_estimated_cost_usd) and spent > 0
    assert f"spent=${spent:.4f}" in caplog.text


def test_warming_opt_out_keeps_normal_cache_markers(priced, tmp_path, monkeypatch):
    from agent.conversation_loop import _redecorate_prompt_cache_for_provider
    from agent.prompt_cache_clock import attempt_facts

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("prompt_caching:\n  cache_ttl: 1h\n  warming_enabled: false\n")
    agent = _openrouter_agent()
    try:
        history = [{"role": "system", "content": "Stable prompt " * 1500}, {"role": "user", "content": "Hello"}]
        messages, _, _ = _redecorate_prompt_cache_for_provider(agent, history)
        request = dict(model=agent.model, messages=messages)
        assert attempt_facts(request)["marker_ttl"] == "1h"
        warmer = pcw.get_prompt_cache_warmer(agent)
        assert warmer.start_in_flight(request) == "keep-alives disabled by configuration"
        assert _arm(agent, request) == "keep-alives disabled by configuration"
        assert warmer._run is None
    finally:
        agent.close()
