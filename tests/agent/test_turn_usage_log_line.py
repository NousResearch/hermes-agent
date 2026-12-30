"""The per-call log line carries what a cost or cache investigation needs: the cache write count, the
provider's response id, and the serving upstream when the route reports one. Existing parsers read a
prefix of the line, so the fields are appended and optional."""
import json
import logging
from types import SimpleNamespace

import pytest


def _agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from run_agent import AIAgent
    return AIAgent(api_key="k", base_url="https://inference-api.nousresearch.com/v1", provider="nous",
                   api_mode="chat_completions", model="anthropic/claude-fable-5.1", session_id="t", platform="cli",
                   quiet_mode=True, skip_context_files=True, skip_memory=True, save_trajectories=False, enabled_toolsets=["file"])


def _usage(read, write, prompt):
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=7, total_tokens=prompt + 7,
                           prompt_tokens_details=SimpleNamespace(cached_tokens=read, cache_write_tokens=write),
                           completion_tokens_details=None)


def _line(agent, caplog, resp):
    from agent import turn_usage
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="agent.turn_usage"):
        turn_usage.record_response_usage(agent, resp, messages=[{"role": "user", "content": "hi"}], api_call_count=1,
                                         api_duration=0.2, compression_attempts=0, max_compression_attempts=3)
    return next(r.getMessage() for r in caplog.records if r.getMessage().startswith("API call #"))


def test_write_id_and_upstream_are_on_the_line(tmp_path, monkeypatch, caplog):
    a = _agent(tmp_path, monkeypatch)
    try:
        line = _line(a, caplog, SimpleNamespace(usage=_usage(34_283, 28_604, 62_889), id="gen-1788636728-qMa1SbYZcwjrvUzJuF1g",
                                                provider="Anthropic", model="anthropic/claude-fable-5.1"))
    finally:
        a.close()
    assert " cache=34283/62889 (55%)" in line
    assert " write=28604" in line
    assert " id=gen-1788636728-qMa1SbYZcwjrvUzJuF1g" in line
    assert " upstream=Anthropic" in line
    # the pre-existing prefix is unchanged, so older parsers keep matching
    assert line.startswith("API call #1: model=anthropic/claude-fable-5.1 provider=nous in=62889 out=7 total=62896 latency=0.2s")


def test_fields_are_omitted_when_absent(tmp_path, monkeypatch, caplog):
    a = _agent(tmp_path, monkeypatch)
    try:
        line = _line(a, caplog, SimpleNamespace(usage=_usage(0, 0, 100), id=None, model="anthropic/claude-fable-5.1"))
    finally:
        a.close()
    assert "write=" not in line and "id=" not in line and "upstream=" not in line


def test_cost_estimator_failure_books_the_call_with_unknown_cost(tmp_path, monkeypatch, caplog):
    """Pricing is optional: an estimator that raises leaves one queued call with no invented cost."""
    from unittest.mock import MagicMock

    from agent import turn_usage

    def broken_estimator(*_a, **_k):
        raise RuntimeError("pricing offline")

    monkeypatch.setattr(turn_usage, "estimate_usage_cost", broken_estimator)
    a = _agent(tmp_path, monkeypatch)
    try:
        a._session_db, a._session_db_created = MagicMock(), True
        _line(a, caplog, SimpleNamespace(usage=_usage(0, 0, 123), id=None, model="anthropic/claude-fable-5.1"))
        calls = a._session_db.queue_token_counts.call_args_list
        assert (a.session_api_calls, a.session_cost_status, a.session_estimated_cost_usd) == (1, "unknown", 0)
    finally:
        a._session_db = None
        a.close()
    assert len(calls) == 1
    kwargs = calls[0].kwargs
    assert (kwargs["input_tokens"], kwargs["output_tokens"], kwargs["api_call_count"]) == (123, 7, 1)
    assert (kwargs["estimated_cost_usd"], kwargs["cost_status"]) == (None, "unknown")


def test_a_config_backend_outage_during_pricing_is_an_unknown_cost(monkeypatch):
    """``ConfigBackendUnavailable`` is a ``SystemExit``: past ``except Exception`` it would end the process."""
    from agent import turn_usage
    from hermes_cli.config_backend import ConfigBackendUnavailable

    def fail(exc):
        def estimate(*_a, **_k):
            raise exc
        monkeypatch.setattr(turn_usage, "estimate_usage_cost", estimate)

    fail(ConfigBackendUnavailable("config plane down"))
    cost = turn_usage.usage_cost_or_unknown("m", _usage(0, 0, 1))
    assert (cost.amount_usd, cost.status) == (None, "unknown")
    fail(SystemExit(3))  # any other exit is a real one
    with pytest.raises(SystemExit):
        turn_usage.usage_cost_or_unknown("m", _usage(0, 0, 1))


def test_usage_is_queued_through_the_writer_handle_with_every_keyword(tmp_path, monkeypatch, caplog):
    """With a writer's handle beside the store, the per-call delta goes to the handle's usage queue and
    carries every keyword the store's queue receives."""
    from unittest.mock import MagicMock

    from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
    a = _agent(tmp_path, monkeypatch)
    resp = SimpleNamespace(usage=_usage(34_283, 28_604, 62_889), id=None, model="anthropic/claude-fable-5.1")
    try:
        a._session_db, a._session_db_created = MagicMock(), True
        _line(a, caplog, resp)
        (store_sid,), kwargs = a._session_db.queue_token_counts.call_args
        a._session_db.reset_mock()
        a.persistence = SimpleNamespace(read_only=False, usage=MagicMock(), sessions=MagicMock())
        _line(a, caplog, resp)
        (sid, delta), _ = a.persistence.usage.queue_usage.call_args
        a._session_db.queue_token_counts.assert_not_called()
    finally:
        a.persistence = a._session_db = None
        a.close()
    tokens = TokenCounts(**{key: kwargs.pop(key) for key in (
        "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")})
    route = BillingRoute(**{key: kwargs.pop(key) for key in ("model", "billing_provider", "billing_base_url", "billing_mode")})
    # The prompt-cache clock is stamped per call (its ``sent_at`` and the deadlines measured from it), so the
    # two calls' clocks match on every other field.
    store_clock, delta_clock = json.loads(kwargs.pop("prompt_cache_clock")), json.loads(delta.prompt_cache_clock)
    for clock in (store_clock, delta_clock):
        assert clock.pop("sent_at")
        for timed in ("guaranteed_until", "estimated_until", "coverage"):
            clock.pop(timed, None)
    assert store_clock == delta_clock
    assert sid == store_sid == "t"
    assert delta == UsageDelta(tokens=tokens, route=route, prompt_cache_clock=delta.prompt_cache_clock, **kwargs)
    assert delta.tokens.cache_write_tokens == 28_604


def test_a_reply_without_usage_settles_the_cache_miss_reading_as_unreported(tmp_path, monkeypatch, caplog):
    """A provider omitting ``usage`` still answered the request: the miss reading turns ``unreported``
    instead of keeping the previous reply's verdict, and no token accounting runs."""
    from agent.prompt_cache_lifecycle.miss import miss_payload, observe_request
    a = _agent(tmp_path, monkeypatch)
    request = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    try:
        observe_request(a, request)
        _line(a, caplog, SimpleNamespace(usage=_usage(0, 9_000, 9_100), id=None, model="m"))
        observe_request(a, request)
        from agent import turn_usage
        turn_usage.record_response_usage(a, SimpleNamespace(usage=None, id=None, model="m"), messages=[],
                                         api_call_count=2, api_duration=0.1, compression_attempts=0,
                                         max_compression_attempts=3)
        state = miss_payload(a)
    finally:
        a.close()
    assert (state["observed"], state["requests"], state["surprises"]) == ("unreported", 2, 0)


def test_forensics_parser_reads_the_new_fields(tmp_path):
    from evals.postmortem.forensics.logcalls import parse_logs
    log = tmp_path / "agent.log"
    log.write_text(
        "2026-09-06 19:32:08,549 INFO [s1] agent.conversation_loop: API call #3: model=anthropic/claude-fable-5.1 provider=nous "
        "in=62889 out=7 total=62896 latency=0.2s cache=34283/62889 (55%) write=28604 id=gen-1788636728-qMa1 upstream=Claude Platform on AWS\n"
        "2026-09-06 19:32:09,549 INFO [s1] agent.conversation_loop: API call #4: model=anthropic/claude-fable-5.1 provider=nous "
        "in=91079 out=7 total=91086 latency=0.2s cache=62887/91079 (69%)\n", encoding="utf-8")
    calls = parse_logs([str(log)], {"s1"})
    assert [c["n"] for c in calls] == [3, 4]
    assert calls[0]["write"] == 28604 and calls[0]["id"] == "gen-1788636728-qMa1" and calls[0]["upstream"] == "Claude Platform on AWS"
    assert "write" not in calls[1] and "id" not in calls[1]


def test_long_decode_context_buckets_use_the_first_hop(tmp_path, monkeypatch, caplog):
    """A multi-hop Gemini long decode sums every hop's re-sent prefix for billing; the context engine's
    prompt AND canonical input/cache buckets carry hop 1, so cache_read never exceeds prompt there."""
    a = _agent(tmp_path, monkeypatch)
    usage = _usage(32_840, 0, 32_968)
    usage.initial_prompt_tokens, usage.initial_cached_tokens = 100, 40
    seen = {}
    monkeypatch.setattr(a.context_compressor, "update_from_response", lambda u: seen.update(u))
    try:
        line = _line(a, caplog, SimpleNamespace(usage=usage, id=None, model="anthropic/claude-fable-5.1"))
    finally:
        a.close()
    assert " in=32968 " in line  # the log line keeps the billed sum
    assert (seen["prompt_tokens"], seen["input_tokens"], seen["cache_read_tokens"]) == (100, 60, 40)


def test_streamed_call_line_carries_headers_and_first_token_time(fake_llm, caplog):
    """Total latency cannot split provider queue/prefill from generation: a real stream through the
    loopback provider puts ``hdr=`` (response headers) and ``ttft=`` (first streamed delta), both
    measured from the request send, on the ``API call #N`` line, after every older field."""
    import re
    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import Text
    fake_llm.push(Text(text="hello there", chunk_chars=64, delay_per_chunk=0.3))
    agent = AIAgent(base_url=fake_llm.base_url, api_key="sk-fake-test", provider="custom", model="fake-model",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"])
    agent.stream_delta_callback = lambda _text: None
    try:
        with caplog.at_level(logging.INFO, logger="agent.turn_usage"):
            agent.run_conversation("hi")
    finally:
        agent.close()
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("API call #"))
    m = re.search(r" hdr=(\d+\.\d+)s ttfb=(\d+\.\d+)s ttft=(\d+\.\d+)s first=text$", line)
    assert m, line
    hdr, ttfb, ttft = map(float, m.groups())
    assert hdr <= ttfb <= ttft and ttft >= 0.25  # the provider held its first content chunk 0.3 s


def test_a_tool_first_codex_call_still_times_its_first_output(fake_llm, caplog):
    """A Responses stream whose first output is a function call (no text) must still report when that
    output started, labelled as a tool, instead of leaving ``ttft`` to the next call's text."""
    import re
    from run_agent import AIAgent
    from tests.fakes.providers.openai_responses import FakeResponsesServer, FunctionCall, Message, Turn
    with FakeResponsesServer([Turn([FunctionCall("todo", {"todos": []})]), Turn([Message("done")])]) as srv:
        agent = AIAgent(base_url=srv.base_url, api_key="sk-fake-test", provider="custom", model="fake-model",
                        api_mode="codex_responses", quiet_mode=True, skip_context_files=True, skip_memory=True,
                        enabled_toolsets=["todo"])
        agent.stream_delta_callback = lambda _text: None
        try:
            with caplog.at_level(logging.INFO, logger="agent.turn_usage"):
                agent.run_conversation("plan it")
        finally:
            agent.close()
    first = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("API call #1:"))
    assert re.search(r" ttft=\d+\.\d+s first=tool$", first), first


def test_a_malformed_timing_record_never_breaks_usage_accounting(tmp_path, monkeypatch, caplog):
    """Timing is diagnostics only: a broken attempt clock drops the suffix, never the usage line."""
    a = _agent(tmp_path, monkeypatch)
    try:
        a._api_timing = {"send": 1.0, "headers": None}
        line = _line(a, caplog, SimpleNamespace(usage=_usage(0, 0, 100), id="r1", model="m"))
    finally:
        a.close()
    assert line.endswith(" id=r1")


def test_a_retired_attempt_returning_late_stamps_only_its_own_clock():
    """Attempt A's headers arrive after retry B was already sent: they land on A's clock, never on
    B's, so B's own headers stamp is still the first one."""
    from agent.stream_diag import api_timed_open, api_timing_start
    agent = SimpleNamespace()
    clocks = {}

    def open_a():
        clocks["b"] = api_timing_start(agent)  # retry B is sent while A still waits for headers
        return "a-stream"

    assert api_timed_open(agent, open_a) == "a-stream"
    assert agent._api_timing is clocks["b"] and "headers" not in clocks["b"]


def test_a_hidden_think_chunk_does_not_stop_the_first_token_clock(fake_llm, caplog):
    """An inline ``<think>`` block shows nothing on a surface without a reasoning pane: ``ttft`` is the
    first text the user actually receives (0.6 s here), not the hidden chunk before it (0.3 s)."""
    import re
    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import Text
    fake_llm.push(Text(text="<think>plan</think>Hi there", chunk_chars=19, delay_per_chunk=0.3))
    agent = AIAgent(base_url=fake_llm.base_url, api_key="sk-fake-test", provider="custom", model="fake-model",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"])
    agent.stream_delta_callback = lambda _text: None
    try:
        with caplog.at_level(logging.INFO, logger="agent.turn_usage"):
            agent.run_conversation("hi")
    finally:
        agent.close()
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("API call #"))
    m = re.search(r" ttft=(\d+\.\d+)s first=text$", line)
    assert m and float(m.group(1)) >= 0.5, line


def test_a_child_conversation_never_consumes_the_parents_turn_line(caplog):
    """A ``delegate_task`` child inherits the turn's context; the turn line still belongs to the agent
    that called the model first, and is logged by its own first output with its own session id."""
    from agent.stream_diag import TURN_TRACE, TurnTrace, bind_turn_trace, note_first_output
    parent, child = SimpleNamespace(session_id="parent"), SimpleNamespace(session_id="child")
    token = TURN_TRACE.set(TurnTrace(session_id="parent"))
    try:
        parent._api_turn_trace = bind_turn_trace(parent)
        child._api_turn_trace = bind_turn_trace(child)
        with caplog.at_level(logging.INFO, logger="agent.stream_diag"):
            note_first_output(child, "text")
            assert not [r for r in caplog.records if r.getMessage().startswith("Turn timing:")]
            note_first_output(parent, "text")
    finally:
        TURN_TRACE.reset(token)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Turn timing:")]
    assert len(lines) == 1 and lines[0].startswith("Turn timing: session=parent ")


def test_a_refusal_only_codex_call_still_times_its_first_output(caplog):
    """A Responses stream that only declines (refusal deltas, no output_text) still reports when the
    refusal started: it is the answer the user gets."""
    import re
    from run_agent import AIAgent
    from tests.fakes.providers.openai_responses import FakeResponsesServer, Refusal, Turn
    with FakeResponsesServer([Turn([Refusal("I can't help with that.")])]) as srv:
        agent = AIAgent(base_url=srv.base_url, api_key="sk-fake-test", provider="custom", model="fake-model",
                        api_mode="codex_responses", quiet_mode=True, skip_context_files=True, skip_memory=True,
                        enabled_toolsets=["todo"])
        agent.stream_delta_callback = lambda _text: None
        try:
            with caplog.at_level(logging.INFO, logger="agent.turn_usage"):
                agent.run_conversation("do the bad thing")
        finally:
            agent.close()
    first = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("API call #1:"))
    assert re.search(r" ttft=\d+\.\d+s first=refusal$", first), first


def test_a_refusal_only_chat_completions_call_still_times_its_first_output(fake_llm, caplog):
    """A Chat Completions stream that only declines (``delta.refusal``, no content) ends the turn on the
    refusal path; the turn's timing line still records when that answer started, as a refusal."""
    from agent.stream_diag import TURN_TRACE, TurnTrace
    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import Text
    fake_llm.push(Text(text=None, refusal="I can't help with that."))
    agent = AIAgent(base_url=fake_llm.base_url, api_key="sk-fake-test", provider="custom", model="fake-model",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"])
    agent.stream_delta_callback = lambda _text: None
    token = TURN_TRACE.set(TurnTrace(session_id="refusal"))
    try:
        with caplog.at_level(logging.INFO, logger="agent.stream_diag"):
            agent.run_conversation("do the bad thing")
    finally:
        TURN_TRACE.reset(token)
        agent.close()
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Turn timing:")]
    assert len(lines) == 1 and " http_send=" in lines[0] and " first_output=refusal" in lines[0], lines


class _Agent:
    """A stand-in hashed by identity and weakly referenceable, like AIAgent (ownership uses weak keys)."""

    def __init__(self, **attrs):
        self.__dict__.update(attrs)


def test_a_stale_attempts_late_output_never_stamps_the_retry(caplog):
    """A worker left reading after its attempt was retired (stale kill, then retry) can still finish
    with a refusal or text: it must not stamp the retry's clock or log the turn line."""
    import threading
    from agent.stream_diag import (TURN_TRACE, TurnTrace, api_timed_open, api_timing_start, bind_turn_trace,
                                   note_first_output, note_refusal)
    agent = _Agent(session_id="s")
    token = TURN_TRACE.set(TurnTrace(session_id="s"))
    try:
        agent._api_turn_trace = bind_turn_trace(agent)
        retired, sent = threading.Event(), threading.Event()

        def stale_worker():
            api_timed_open(agent, lambda: None)  # attempt A sends from its own worker thread
            sent.set()
            retired.wait(5)
            note_refusal(agent, stop_reason="refusal")  # A finishes after the retry started
            note_first_output(agent, "text")

        worker = threading.Thread(target=stale_worker)
        worker.start()
        sent.wait(5)
        retry = api_timing_start(agent)  # attempt B
        with caplog.at_level(logging.INFO, logger="agent.stream_diag"):
            retired.set()
            worker.join(5)
        assert "first_delta" not in retry and agent._api_turn_trace.logged is False
        assert not [r for r in caplog.records if r.getMessage().startswith("Turn timing:")]
    finally:
        TURN_TRACE.reset(token)


def test_a_finished_agent_leaves_no_attempt_clock_on_its_worker_thread():
    """Pool workers outlive the agents they stream for: an agent's attempt ownership goes with it."""
    import gc
    from agent import stream_diag
    stream_diag.api_timed_open(_Agent(session_id="gone"), lambda: None)
    gc.collect()
    assert len(stream_diag._attempt_owner.by_agent) == 0


def _turn_line(fake_llm, caplog, *script, **agent_kwargs):
    from agent.stream_diag import TURN_TRACE, TurnTrace
    from run_agent import AIAgent
    fake_llm.push(*script)
    agent = AIAgent(base_url=fake_llm.base_url, api_key="sk-fake-test", provider="custom", model="fake-model",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                    **agent_kwargs)
    agent.stream_delta_callback = lambda _text: None
    agent._api_max_retries = 2
    token = TURN_TRACE.set(TurnTrace(session_id="s"))
    try:
        with caplog.at_level(logging.INFO, logger="agent.stream_diag"):
            agent.run_conversation("hi")
    finally:
        TURN_TRACE.reset(token)
        agent.close()
    return next(r.getMessage() for r in caplog.records if r.getMessage().startswith("Turn timing:"))


def test_a_retried_request_says_how_many_sends_preceded_the_first_output(fake_llm, caplog):
    """A 429 retry's wait sits between prompt_built and the answering request's http_send: the turn
    line counts the sends so that gap is not read as prompt or client time; one send adds nothing."""
    from tests.fakes.fake_llm_provider import Error, Text
    assert " sends=" not in _turn_line(fake_llm, caplog, Text(text="hello", chunk_chars=64))
    caplog.clear()
    line = _turn_line(fake_llm, caplog, Error(status=429, retry_after=0.2), Text(text="hello", chunk_chars=64))
    assert line.endswith(" sends=2") and " first_output=text " in line, line


def test_the_non_streaming_5xx_probe_times_its_output_from_its_own_send(fake_llm, caplog):
    """A stream killed by a 5xx is re-issued once without streaming: that probe is a second send on its
    own clock, so the replayed text is not timed from the dead stream's send."""
    from tests.fakes.fake_llm_provider import Error, Text
    line = _turn_line(fake_llm, caplog, Error(status=500), Text(text="hello", chunk_chars=64))
    assert line.endswith(" sends=2") and " first_output=text " in line, line


def test_a_tool_only_5xx_probe_reply_is_the_turns_first_output(fake_llm, caplog):
    """The probe's tool-call-only reply is the first output: the turn line must not wait for (and
    count) the follow-up request that answers after the tool ran."""
    from tests.fakes.fake_llm_provider import Error, Text, ToolCall
    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
        line = _turn_line(fake_llm, caplog, Error(status=500), ToolCall(name="todo", args={}),
                          Text(text="done", chunk_chars=64))
    assert line.endswith(" sends=2") and " first_output=tool " in line, line
    first_call = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("API call #1:"))
    assert first_call.endswith(" first=tool"), first_call


@pytest.mark.parametrize("reply, kind", [
    ({"text": "", "refusal": "I can't help with that."}, "refusal"),
    ({"text": "", "finish_reason": "content_filter"}, "refusal"),
    ({"text": "partial", "finish_reason": "content_filter"}, "text"),
], ids=["refusal-only", "empty-content-filter", "text-before-filter-keeps-its-stamp"])
def test_a_refusing_5xx_probe_reply_is_the_turns_first_output(fake_llm, caplog, reply, kind):
    """A refusal from the non-streaming 5xx probe is first output on the probe's send: the turn line
    must not wait for (and count) the fallback request the refusal triggers; earlier text keeps its stamp."""
    from tests.fakes.fake_llm_provider import Error, FakeLLMServer, Text
    with FakeLLMServer([Text(text="from fallback", chunk_chars=64)]) as fallback:
        line = _turn_line(fake_llm, caplog, Error(status=500), Text(chunk_chars=64, **reply),
                          fallback_model={"provider": "custom", "model": "fallback-model",
                                          "base_url": fallback.base_url, "api_key": "sk-fake-fallback"})
    assert line.endswith(" sends=2") and f" first_output={kind} " in line, line


def test_replayed_refusal_reads_model_extra_and_ignores_malformed_payloads(caplog):
    """The replay stamps a refusal parked in ``model_extra`` (as the stream's ``delta.refusal``) and
    stamps nothing, without a swallowed fault, for malformed or non-refusal payloads."""
    from agent.chat_completion_helpers import _StreamingCall
    from agent.stream_diag import api_timing_start
    ns = SimpleNamespace
    refusing = ns(choices=[ns(finish_reason="stop", message=ns(content=None, refusal=None,
                                                             model_extra={"refusal": "I can't."}))])
    malformed = [ns(choices={"0": None}), ns(choices="content_filter"), ns(choices=[None]),
                 ns(choices=[ns(finish_reason="stop", message=ns(content=None, refusal={"reason": "x"}))]),
                 ns(choices=[ns(finish_reason="stop", message=ns(content=None, refusal="  "))])]
    def replay(calls, reason="stop"):
        return ns(choices=[ns(finish_reason=reason, message=ns(content=None, tool_calls=calls))])

    malformed.extend([replay([None]), replay([ns(function=ns())]), replay(42)])
    filtered = replay([None], "content_filter")
    upper = replay([], "CONTENT_FILTER")
    mixed = replay([None, ns(function=ns(name="todo"))])
    for response, kind in [(refusing, "refusal"), (filtered, "refusal"), (upper, "refusal"), (mixed, "tool"),
                           *((m, None) for m in malformed)]:
        agent = _Agent(session_id="s")
        timing = api_timing_start(agent)
        call = ns(agent=agent, _emit_reasoning=None, _fire_first_delta=None)
        with caplog.at_level(logging.DEBUG, logger="agent.stream_diag"):
            assert _StreamingCall._replay_final_response(call, response) is response
        assert timing.get("first_kind") == kind, response
    assert not [r for r in caplog.records if "timing diagnostic" in r.getMessage()]


@pytest.mark.parametrize("finish", ["tool_calls", "content_filter"])
def test_replayed_text_blocks_precede_tool_or_filter(tmp_path, monkeypatch, finish):
    from agent.chat_completion_helpers import _StreamingCall
    from agent.stream_diag import api_timing_start
    agent = _agent(tmp_path, monkeypatch)
    try:
        deltas = []
        agent.stream_delta_callback = deltas.append
        call = _StreamingCall.__new__(_StreamingCall)
        call.agent = agent
        monkeypatch.setattr(call, "_fire_first_delta", lambda: None)
        blocks = [{"type": "text", "text": part} for part in ("par", "tial")]
        tools = [SimpleNamespace(function=SimpleNamespace(name="todo"))] if finish == "tool_calls" else None
        message = SimpleNamespace(content=blocks, tool_calls=tools)
        timing = api_timing_start(agent)
        call._replay_final_response(SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)]))
        assert timing.get("first_kind") == "text"
        assert deltas == ["par\ntial"]
    finally:
        agent.close()


def test_missing_choices_still_fails_replay_so_the_original_5xx_can_retry():
    from agent.chat_completion_helpers import _StreamingCall
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = _Agent(session_id="s")
    with pytest.raises(AttributeError, match="choices"):
        call._replay_final_response(SimpleNamespace())


def test_a_mixed_text_and_tool_5xx_probe_reply_keeps_text_first(fake_llm, caplog):
    """Text the probe replays before its tool call is the first output; the tool stamp does not override it."""
    from tests.fakes.fake_llm_provider import Error, Text, ToolCall
    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
        line = _turn_line(fake_llm, caplog, Error(status=500), ToolCall(name="todo", args={}, text="looking"),
                          Text(text="done", chunk_chars=64))
    assert line.endswith(" sends=2") and " first_output=text " in line, line
    first_call = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("API call #1:"))
    assert first_call.endswith(" first=text"), first_call


def test_a_superseded_writers_replay_stamps_no_tool_or_refusal(tmp_path, monkeypatch):
    """A replay on a thread whose stream claim a newer attempt superseded is fenced like its deltas:
    its text, tool call and refusal stamp nothing; the same reply on the current writer does stamp."""
    import threading
    from agent.chat_completion_helpers import _StreamingCall
    from agent.stream_diag import api_timing_start
    ns = SimpleNamespace
    reply = ns(choices=[ns(finish_reason="content_filter", message=ns(
        content="hi", refusal="no", tool_calls=[ns(id="c1", function=ns(name="todo", arguments="{}"))]))])
    agent = _agent(tmp_path, monkeypatch)
    try:
        for superseded, kind in ((False, "text"), (True, None)):
            agent._claim_stream_writer()
            if superseded:
                newer = threading.Thread(target=agent._claim_stream_writer)
                newer.start()
                newer.join(5)
            timing = api_timing_start(agent)
            _StreamingCall._replay_final_response(ns(agent=agent, _emit_reasoning=None, _fire_first_delta=lambda: None),
                                                  reply)
            assert timing.get("first_kind") == kind, (superseded, timing)
        for content in ("", None):  # no text to fence: only the tool/refusal stamps could fire
            reply.choices[0].message.content = content
            timing = api_timing_start(agent)
            _StreamingCall._replay_final_response(ns(agent=agent, _emit_reasoning=None, _fire_first_delta=lambda: None),
                                                  reply)
            assert "first_kind" not in timing, timing
    finally:
        agent.close()


def _thought_reply(content, *, thought=True, reasoning=None):
    ns = SimpleNamespace
    extra = {"google": {"thought": True}} if thought else None
    message = ns(content=content, reasoning_content=reasoning, extra_content=extra, tool_calls=None, refusal=None)
    return ns(choices=[ns(finish_reason="stop", message=message)])


@pytest.mark.parametrize("content, thought", [
    ([{"type": "text", "text": "internal"}, {"type": "text", "text": "plan"}], "internal\nplan"),  # intake's decoder
    ("internal plan", "internal plan")])
@pytest.mark.parametrize("reasoning", [None, "explicit; "])
def test_replayed_google_thought_content_routes_to_reasoning_like_the_live_stream(tmp_path, monkeypatch,
                                                                                content, thought, reasoning):
    """A Google/Vertex thought-flagged reply replays as reasoning (joined after any explicit reasoning),
    never as visible text, the same as the live stream's ``route_google_thought``."""
    from agent.chat_completion_helpers import _StreamingCall
    from agent.stream_diag import api_timing_start
    agent = _agent(tmp_path, monkeypatch)
    try:
        deltas, thoughts = [], []
        agent.stream_delta_callback = deltas.append
        agent.reasoning_callback = thoughts.append
        call = _StreamingCall.__new__(_StreamingCall)
        call.agent = agent
        monkeypatch.setattr(call, "_fire_first_delta", lambda: None)
        timing = api_timing_start(agent)
        reply = _thought_reply(content, reasoning=reasoning)
        call._replay_final_response(reply)
        assert deltas == []
        assert "".join(thoughts) == (reasoning or "") + thought
        assert (reply.choices[0].message.content, reply.choices[0].message.reasoning_content) == (None, "".join(thoughts))
        assert timing.get("first_kind") != "text", timing
    finally:
        agent.close()


def test_replayed_unflagged_list_text_stays_visible_and_superseded_thoughts_are_fenced(tmp_path, monkeypatch):
    import threading
    from agent.chat_completion_helpers import _StreamingCall
    from agent.stream_diag import api_timing_start
    agent = _agent(tmp_path, monkeypatch)
    try:
        deltas, thoughts = [], []
        agent.stream_delta_callback = deltas.append
        agent.reasoning_callback = thoughts.append
        call = _StreamingCall.__new__(_StreamingCall)
        call.agent = agent
        monkeypatch.setattr(call, "_fire_first_delta", lambda: None)
        call._replay_final_response(_thought_reply([{"type": "text", "text": "hi"}], thought=False))
        assert deltas == ["hi"] and thoughts == []
        deltas.clear()
        agent._claim_stream_writer()
        newer = threading.Thread(target=agent._claim_stream_writer)
        newer.start()
        newer.join(5)
        timing = api_timing_start(agent)
        call._replay_final_response(_thought_reply([{"type": "text", "text": "secret"}], reasoning="r"))
        assert deltas == [] and thoughts == [] and "first_kind" not in timing, (deltas, thoughts, timing)
    finally:
        agent.close()



class _StubSessionDB:
    def __init__(self):
        self.queued = []

    def queue_token_counts(self, session_id, **kwargs):
        self.queued.append((session_id, kwargs))


def test_provider_reported_cost_joins_the_sessions_one_running_total(tmp_path, monkeypatch):
    """A reported cost and the estimated side calls add up in the same stored column: every total reads that one,
    and a second column would hide whichever part it does not hold."""
    a = _agent(tmp_path, monkeypatch)
    try:
        stub = _StubSessionDB()
        a._session_db = stub
        a._session_db_created = True
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=7, total_tokens=107,
                                prompt_tokens_details=SimpleNamespace(cached_tokens=0, cache_write_tokens=0),
                                completion_tokens_details=None, cost=0.00002510375)
        from agent import turn_usage
        turn_usage.record_response_usage(
            a, SimpleNamespace(usage=usage), messages=[{"role": "user", "content": "hi"}],
            api_call_count=1, api_duration=0.2, compression_attempts=0, max_compression_attempts=3)
        (_sid, kw), = stub.queued
        assert (kw["cost_status"], kw["cost_source"]) == ("actual", "provider_cost_api")
        assert abs(kw["estimated_cost_usd"] - 0.00002510375) < 1e-15
        assert kw.get("actual_cost_usd") is None
    finally:
        a.close()
