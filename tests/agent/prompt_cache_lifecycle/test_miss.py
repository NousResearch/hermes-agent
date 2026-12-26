"""The local prompt-cache miss explanation: observed miss apart from its suspected cause, content-free."""

import json
import time
import uuid
from types import SimpleNamespace

from agent.prompt_cache_clock import PROVEN, CacheEvent, _display_route
from agent.prompt_cache_lifecycle.miss import miss_payload, observe_request, observe_response, render_miss_line
from agent.usage_pricing import normalize_usage

SECRET = "the user's private prompt text"


def _agent(session_id=None):
    return SimpleNamespace(session_id=session_id or uuid.uuid4().hex, provider="anthropic", base_url="https://api.anthropic.com",
                           model="claude-test", context_compressor=SimpleNamespace(compression_count=0),
                           _session_db=None, _delegate_depth=0)


def _request(*, effort="medium", tools=("read_file",), turns=1, thinking=None, cache_key=None):
    messages = [{"role": "system", "content": SECRET}]
    for n in range(turns):
        messages += [{"role": "user", "content": f"{SECRET} {n}"}, {"role": "assistant", "content": "ok"}]
    request = {"model": "claude-test", "tools": [{"name": name} for name in tools], "messages": messages,
               "output_config": {"effort": effort}}
    if thinking:
        request["thinking"] = {"type": thinking}
    if cache_key:
        request["prompt_cache_key"] = cache_key
    return request


def _turn(agent, request, *, read, write, prompt=10_000, upstream=None):
    observe_request(agent, request)
    observe_response(agent, SimpleNamespace(cache_read_tokens=read, cache_write_tokens=write, prompt_tokens=prompt,
                                            cache_reported=True, cache_write_reported=True), upstream=upstream)
    return miss_payload(agent)


def _prove_expired(agent):
    now = time.time()
    agent._prompt_cache_clock = CacheEvent(
        route=_display_route(agent), destination=_display_route(agent), route_class="anthropic_spec",
        requested_ttl="5m", sent_at=now - 400, read_tokens=9_000, write_tokens=0, tier="5m", confidence=PROVEN,
        reason="anthropic_usage_split", coverage={"5m": now - 100}, guaranteed_until=now - 100,
        estimated_until=now - 100, session_id=agent.session_id, generation=None)
    agent._prompt_cache_clock_restored, agent._prompt_cache_compression_mark = True, 0


def test_each_miss_names_the_change_that_caused_it_and_counts_expected_apart():
    agent = _agent()
    assert _turn(agent, _request(), read=0, write=9_000)["observed"] == "first"
    assert _turn(agent, _request(turns=2), read=9_000, write=500)["observed"] == "hit"

    # Only the effort changed: the prompt pieces match, so effort is the likely cause.
    state = _turn(agent, _request(effort="high", turns=3), read=0, write=10_000)
    assert (state["observed"], state["last"]["cause"], state["last"]["confidence"]) == ("miss", "effort_changed", "likely")
    # Only the tool list changed: the first changed piece is the tools.
    state = _turn(agent, _request(effort="high", tools=("read_file", "web_search"), turns=4), read=0, write=10_000)
    assert (state["last"]["cause"], state["last"]["diverged_at"]) == ("tools_changed", "tools")

    # Only the thinking mode changed.
    base = dict(effort="high", tools=("read_file", "web_search"))
    state = _turn(agent, _request(**base, thinking="adaptive", turns=5), read=0, write=10_000)
    assert (state["last"]["cause"], state["last"]["confidence"]) == ("thinking_changed", "likely")
    base["thinking"] = "adaptive"
    # Only the cache scope changed: the same agent now asks under another cache key.
    state = _turn(agent, _request(**base, cache_key="k2", turns=6), read=0, write=10_000)
    assert (state["last"]["cause"], state["last"]["diverged_at"]) == ("scope_changed", "none")
    base["cache_key"] = "k2"
    # Only the upstream that served the reply changed.
    _turn(agent, _request(**base, turns=7), read=10_000, write=0, upstream="Anthropic")
    state = _turn(agent, _request(**base, turns=8), read=0, write=10_000, upstream="Google")
    assert (state["last"]["cause"], state["last"]["confidence"]) == ("upstream_changed", "likely")

    # An identical request read cold, with no clock proof: nothing changed on Hermes' side, cause unknown;
    # never blamed on expiry.
    same = _request(**base, turns=9)
    _turn(agent, same, read=10_000, write=0, upstream="Google")
    state = _turn(agent, same, read=0, write=10_000, upstream="Google")
    assert (state["last"]["cause"], state["last"]["confidence"]) == ("unexplained", "unknown")
    # The same cold read after the clock proved the entry ended: expiry, as a possibility.
    _turn(agent, same, read=10_000, write=0)
    _prove_expired(agent)
    state = _turn(agent, same, read=0, write=10_000)
    assert (state["last"]["cause"], state["last"]["confidence"]) == ("expired", "possible")
    assert (state["surprises"], state["expected"]) == (7, 0)
    # The provider-reported writes are kept apart from Hermes' estimate of what was not read.
    _turn(agent, same, read=10_000, write=0)
    state = _turn(agent, same, read=1_000, write=8_000)
    assert (state["written_tokens"], state["recached_tokens"]) == (78_000, 79_000)

    # A controlled compaction is expected and counted apart from the surprises, even though the session's
    # agent was rebuilt for it: the rebuilt agent picks up the conversation's ledger.
    agent._prompt_cache_clock = None
    _turn(agent, same, read=10_000, write=0)
    agent = _agent(agent.session_id)
    agent.context_compressor.compression_count = 1
    state = _turn(agent, _request(turns=1), read=0, write=4_000, prompt=4_000)
    assert (state["last"]["kind"], state["last"]["cause"], state["expected"], state["surprises"]) == (
        "expected", "compaction", 1, 8)

    # A later hit moves the observation on and keeps the last miss as it was.
    last = state["last"]
    state = _turn(agent, _request(turns=2), read=4_000, write=300, prompt=4_300)
    assert state["observed"] == "hit" and state["last"] == last


def test_unreported_cache_is_unknown_explicit_zero_is_a_miss_and_nothing_stored_carries_the_prompt():
    agent = _agent()
    reply = lambda usage: observe_response(agent, normalize_usage(usage, provider="openrouter"))
    observe_request(agent, _request())
    reply({"prompt_tokens": 9_000, "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 9_000}})
    # No cache counter on the wire: a hit cannot be told from a miss, so nothing is counted.
    observe_request(agent, _request(turns=2))
    reply({"prompt_tokens": 9_500})
    state = miss_payload(agent)
    assert (state["observed"], state["surprises"], state["expected"]) == ("unreported", 0, 0)
    assert "unknown" in (render_miss_line(state) or "")
    # An explicit zero read is a reported cold read: a miss.
    observe_request(agent, _request(turns=3))
    reply({"prompt_tokens": 9_900, "prompt_tokens_details": {"cached_tokens": 0}})
    assert miss_payload(agent)["observed"] == "miss"
    assert SECRET not in json.dumps(miss_payload(agent)) and SECRET not in repr(agent._prompt_cache_miss_ledger)
    # A warm read, then a reply naming only a write counter: no read was observed, so no miss is counted.
    observe_request(agent, _request(turns=4))
    reply({"prompt_tokens": 9_900, "prompt_tokens_details": {"cached_tokens": 9_000}})
    observe_request(agent, _request(turns=5))
    reply({"prompt_tokens": 10_000, "prompt_tokens_details": {"cache_write_tokens": 500}})
    state = miss_payload(agent)
    assert (state["observed"], state["surprises"]) == ("unreported", 1)
    # A cold read naming no write counter (this one and the one above): the write is unknown, never a
    # reported zero.
    observe_request(agent, _request(turns=6))
    reply({"prompt_tokens": 10_100, "prompt_tokens_details": {"cached_tokens": 0}})
    state = miss_payload(agent)
    assert (state["observed"], state["last"]["write_tokens"], state["writes_unknown"]) == ("miss", None, 2)

    # A subagent keeps its own ledger and its misses reach the root chat's tally.
    child = _agent()
    child._delegate_depth, child._delegate_parent_ref = 1, (lambda: agent)
    assert _turn(child, _request(), read=0, write=9_000)["scope"] == "child"
    _turn(child, _request(turns=2), read=0, write=9_500)
    children = miss_payload(agent)["children"]
    assert (children["surprises"], children["written_tokens"], miss_payload(agent)["scope"]) == (1, 9_500, "main")


def test_a_rebuilt_agent_keeps_its_profiles_history_and_another_profile_never_sees_it(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "alpha"))
    agent = _agent()
    _turn(agent, _request(), read=0, write=9_000)
    _turn(agent, _request(effort="high", turns=2), read=0, write=9_500)
    assert miss_payload(_agent(agent.session_id))["surprises"] == 1  # same profile, rebuilt agent
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "beta"))
    assert miss_payload(_agent(agent.session_id)) is None  # same session id, other profile


def test_reads_without_write_counters_keep_counting_each_cold_reply_and_show_writes_as_unknown():
    """A route reporting reads but never writes: every cold read after a warm one is its own miss, and
    ``/context`` never claims a reported zero write for them."""
    agent = _agent()
    reply = lambda cached: observe_response(agent, normalize_usage(
        {"prompt_tokens": 10_000, "prompt_tokens_details": {"cached_tokens": cached}}, provider="openrouter"))
    for turn, cached in enumerate((9_000, 9_000, 0, 0, 0), start=1):
        observe_request(agent, _request(turns=turn))
        reply(cached)
    state = miss_payload(agent)
    assert (state["observed"], state["surprises"], state["writes_unknown"]) == ("miss", 3, 3)
    line = render_miss_line(state) or ""
    assert "writes not reported" in line and "as reported" not in line, line  # no reported total at all


def test_after_compaction_a_fully_cached_shorter_prompt_is_a_hit_and_repeated_cold_reads_stay_misses():
    """Reads reported, writes not: compaction shrinks a 40,000-token prompt to 8,000. A reply reading all
    8,000 is a hit; repeated cold reads stay misses. Only a reported prompt total proves the shrink: an
    Anthropic-shape reply without its write counter (input excludes writes) or no total at all proves nothing."""
    def run(reads, usage):
        agent = _agent()
        for turn, cached in enumerate(reads):
            agent.context_compressor.compression_count = int(turn > 0)
            observe_request(agent, _request(turns=turn + 1))
            observe_response(agent, normalize_usage(usage(40_000 if turn == 0 else 8_000, cached), **route))
        state = miss_payload(agent) or {}
        return state["observed"], state["expected"], state["surprises"]

    route = {"provider": "openrouter"}
    chat = lambda total, cached: {"prompt_tokens": total, "prompt_tokens_details": {"cached_tokens": cached}}
    assert run((40_000, 8_000, 8_000, 8_000), chat) == ("hit", 0, 0)
    assert run((40_000, 0, 0, 0), chat) == ("miss", 1, 2)
    no_total = lambda total, cached: {"prompt_tokens_details": {"cached_tokens": cached}}
    assert run((40_000, 8_000, 8_000, 8_000), no_total)[0] == "miss"  # absent total is not a zero-size prompt
    route = {"provider": "anthropic", "api_mode": "anthropic_messages"}
    no_write = lambda total, cached: {"input_tokens": total - cached, "cache_read_input_tokens": cached}
    assert run((40_000, 8_000, 8_000, 8_000), no_write)[0] == "miss"  # writes may hide outside input_tokens


def test_a_background_review_fork_never_moves_its_chats_baseline_or_in_flight_request():
    """The review fork shares the chat's session id; its own requests and replies stay out of the chat's
    ledger, so a reply is always judged against the request that produced it."""
    chat = _agent()
    _turn(chat, _request(), read=0, write=9_000)
    fork = _agent(chat.session_id)
    fork._persist_disabled, fork._memory_write_origin = True, "background_review"
    observe_request(chat, _request(turns=2))  # the chat's request is in flight ...
    _turn(fork, _request(effort="low", turns=9), read=0, write=0)  # ... while the review runs cold
    observe_response(chat, SimpleNamespace(cache_read_tokens=9_000, cache_write_tokens=500, prompt_tokens=9_500,
                                           cache_reported=True, cache_write_reported=True))
    state = miss_payload(chat)
    assert (state["observed"], state["requests"], state["surprises"]) == ("hit", 2, 0)
    assert miss_payload(_agent(chat.session_id))["requests"] == 2  # a rebuilt chat agent sees only its own


def _live_clock(agent):
    """A valid, proven window recorded before any compaction (the compressor mark is 0)."""
    now = time.time()
    agent._prompt_cache_clock = CacheEvent(
        route=_display_route(agent), destination=_display_route(agent), route_class="anthropic_spec",
        requested_ttl="5m", sent_at=now - 10, read_tokens=9_000, write_tokens=0, tier="5m", confidence=PROVEN,
        reason="anthropic_usage_split", coverage={"5m": now + 290}, guaranteed_until=now + 290,
        estimated_until=now + 290, session_id=agent.session_id, generation=None)
    agent._prompt_cache_clock_restored, agent._prompt_cache_compression_mark = True, 0


def _chat_reply(agent, cached, *, total=10_000, write=None):
    details = {"cached_tokens": cached}
    if write is not None:
        details["cache_write_tokens"] = write
    observe_response(agent, normalize_usage({"prompt_tokens": total, "prompt_tokens_details": details},
                                            provider="openrouter"))


def test_one_compaction_explains_one_cold_reply_and_later_cold_replies_are_surprises():
    """Reads reported, writes not: a cold reply touches no cache, so the clock keeps its "compacted" reason.
    Only the first request after the rewrite is the expected rebuild."""
    agent = _agent()
    _live_clock(agent)
    observe_request(agent, _request())
    _chat_reply(agent, 9_000)
    agent.context_compressor.compression_count = 1
    for turn in range(2, 5):
        observe_request(agent, _request(turns=turn))
        _chat_reply(agent, 0)
    state = miss_payload(agent)
    assert (state["expected"], state["surprises"]) == (1, 2), state


def test_explicit_zero_writes_keep_the_baseline_so_each_cold_reply_counts():
    """A reported zero write (chat completions, Bedrock) on a cold reply must not erase the baseline."""
    agent = _agent()
    for turn, (cached, write) in enumerate(((9_000, 0), (0, 0), (0, 0)), start=1):
        observe_request(agent, _request(turns=turn))
        _chat_reply(agent, cached, write=write)
    state = miss_payload(agent)
    assert (state["observed"], state["surprises"], state["writes_unknown"]) == ("miss", 2, 0), state


def test_a_rotated_session_keeps_its_history_for_a_rebuilt_agent():
    agent = _agent()
    _turn(agent, _request(), read=0, write=9_000)
    _turn(agent, _request(effort="high", turns=2), read=0, write=9_500)
    agent.session_id = "rotated-" + uuid.uuid4().hex  # rotating compaction: same agent, no session reset
    agent.context_compressor.compression_count = 1
    _turn(agent, _request(turns=3), read=0, write=4_000, prompt=4_000)
    rebuilt = miss_payload(_agent(agent.session_id))
    assert rebuilt is not None and (rebuilt["surprises"], rebuilt["expected"]) == (1, 1), rebuilt


def test_a_session_switch_on_a_reused_agent_starts_the_new_chats_ledger_and_resume_restores_the_old():
    from agent.prompt_cache_lifecycle.warmer import reset_prompt_cache_session

    agent = _agent()
    first = agent.session_id
    _turn(agent, _request(), read=0, write=9_000)
    _turn(agent, _request(effort="high", turns=2), read=0, write=9_500)
    # A background child spawned while the first chat is current.
    child = _agent()
    child._delegate_depth, child._delegate_parent_ref = 1, (lambda: agent)
    from agent.prompt_cache_lifecycle.miss import bind_child_root
    bind_child_root(child, agent)
    _turn(child, _request(), read=0, write=9_000)

    agent.session_id = "new-" + uuid.uuid4().hex  # /new, /resume or /branch on the same agent
    reset_prompt_cache_session(agent)
    assert miss_payload(agent) is None
    assert _turn(agent, _request(), read=0, write=9_000)["observed"] == "first"
    assert miss_payload(_agent(agent.session_id))["requests"] == 1
    # The late child reply still belongs to the chat it was spawned for.
    _turn(child, _request(turns=2), read=0, write=9_500)
    assert miss_payload(agent)["children"] is None
    agent.session_id = first
    reset_prompt_cache_session(agent)
    state = miss_payload(agent)
    assert (state["surprises"], state["children"]["surprises"]) == (1, 1), state


def test_parallel_child_replies_never_lose_a_tally_update(monkeypatch):
    import threading

    from agent.prompt_cache_lifecycle import miss

    root = _agent()
    _turn(root, _request(), read=0, write=9_000)  # the root chat has a ledger to show
    children = []
    for _ in range(2):
        child = _agent()
        child._delegate_depth, child._delegate_parent_ref = 1, (lambda: root)
        _turn(child, _request(), read=0, write=9_000)
        observe_request(child, _request(turns=2))
        children.append(child)
    # Force both folds to read the root's tally before either publishes it.
    barrier, original = threading.Barrier(2, timeout=0.5), miss.ChildTally

    def slow_tally(*args, **kwargs):
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass
        return original(*args, **kwargs)

    monkeypatch.setattr(miss, "ChildTally", slow_tally)
    usage = SimpleNamespace(cache_read_tokens=0, cache_write_tokens=100, prompt_tokens=10_000,
                            cache_reported=True, cache_write_reported=True)
    threads = [threading.Thread(target=observe_response, args=(child, usage)) for child in children]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    tally = miss_payload(root)["children"]
    assert (tally["surprises"], tally["written_tokens"]) == (2, 200), tally


def test_context_line_keeps_history_after_an_unreported_reply_and_never_calls_unknown_writes_reported():
    agent = _agent()
    reply = lambda details: observe_response(agent, normalize_usage(
        {"prompt_tokens": 10_000, "prompt_tokens_details": details}, provider="openrouter"))
    observe_request(agent, _request())
    reply({"cached_tokens": 9_000})
    observe_request(agent, _request(turns=2))
    reply({"cached_tokens": 0})
    line = render_miss_line(miss_payload(agent)) or ""
    assert "as reported" not in line and "not reported" in line, line
    observe_request(agent, _request(turns=3))
    observe_response(agent, normalize_usage({"prompt_tokens": 10_000}, provider="openrouter"))
    state = miss_payload(agent)
    line = render_miss_line(state) or ""
    assert state["observed"] == "unreported" and "1 unexpected" in line and "Last cache miss" in line, line
    assert "does not report cache reads" not in line, line


def test_the_miss_ledger_observes_the_request_execution_middleware_sent(monkeypatch):
    """Execution middleware may rewrite the request; the ledger must judge the reply on what went out,
    and a short-circuited attempt must not leave an earlier attempt's facts in flight."""
    from agent import turn_api_call
    from hermes_cli import middleware

    agent = _agent()
    agent.api_mode, agent.platform = "chat_completions", "cli"
    agent._has_pending_redirect = lambda: False
    sent = []
    agent._interruptible_streaming_api_call = lambda kwargs, on_first_delta=None: sent.append(kwargs) or "reply"
    monkeypatch.setattr(turn_api_call, "_should_stream", lambda _agent: True)
    monkeypatch.setattr(turn_api_call, "bind_turn_trace", lambda _agent: None)
    monkeypatch.setattr(turn_api_call, "note_model_dispatch", lambda _agent: None)

    def perform(request):
        return turn_api_call.perform_api_call(
            agent, api_kwargs=request, _original_api_kwargs=request, _llm_middleware_trace=[],
            _moa_prepared_request=None, _retry=SimpleNamespace(), thinking_spinner=None, retry_count=0,
            api_call_count=1, api_request_id="req", effective_task_id="task", turn_id="turn", interrupted=False)

    raise_effort = lambda request, next_call, **_: next_call({**request, "output_config": {"effort": "high"}})
    monkeypatch.setattr(middleware, "run_llm_execution_middleware", raise_effort)
    perform(_request(effort="low"))
    assert sent[-1]["output_config"]["effort"] == "high"
    assert agent._prompt_cache_miss_ledger.in_flight.effort == "high"

    monkeypatch.setattr(middleware, "run_llm_execution_middleware", lambda request, next_call, **_: "cached reply")
    from agent.prompt_cache_lifecycle.miss import abandon_request
    abandon_request(agent)  # what the request builder does before every attempt
    perform(_request(effort="low", turns=2))
    assert agent._prompt_cache_miss_ledger.in_flight is None


def test_a_second_route_change_explains_its_first_cold_reply_while_the_clock_still_says_route_changed():
    """Reads reported, writes not: no reply touches the cache, so the clock keeps "route_changed" from the first
    switch. A second (base-URL-only) switch is a new rewrite Hermes caused; only the reply after it is expected."""
    agent = _agent()
    _live_clock(agent)
    observe_request(agent, _request())
    _chat_reply(agent, 9_000)
    for turn, base_url in enumerate(("https://proxy-a.example/v1", "https://proxy-b.example/v1", None), start=2):
        if base_url:
            agent.base_url = base_url
        observe_request(agent, _request(turns=turn))
        _chat_reply(agent, 0)
    state = miss_payload(agent)
    assert (state["expected"], state["surprises"]) == (2, 1), state


def _build_and_send(monkeypatch, agent, request, *, middleware=None):
    """``build_api_request`` then ``perform_api_call`` with the transport, hooks and payload builder stubbed."""
    from agent import turn_api_call, turn_api_request
    from hermes_cli import middleware as middleware_module

    built = SimpleNamespace(api_kwargs=request, api_messages=request["messages"], _moa_prepared_request=None,
                            _llm_middleware_trace=[])
    monkeypatch.setattr(turn_api_request, "build_request_payload", lambda *a, **k: built)
    monkeypatch.setattr(turn_api_request, "start_in_flight_prompt_cache_warming", lambda *a, **k: None)
    monkeypatch.setattr(turn_api_request, "_fire_pre_api_request_hook", lambda *a, **k: None)
    monkeypatch.setattr(turn_api_call, "_should_stream", lambda _agent: True)
    monkeypatch.setattr(turn_api_call, "bind_turn_trace", lambda _agent: None)
    monkeypatch.setattr(turn_api_call, "note_model_dispatch", lambda _agent: None)
    if middleware is not None:
        monkeypatch.setattr(middleware_module, "run_llm_execution_middleware", middleware)
    turn_api_request.build_api_request(
        agent, api_messages=request["messages"], _moa_prepared_request=None, tools_for_api=None, system_message=None,
        messages=request["messages"], original_user_message="", approx_tokens=0, total_chars=0, retry_count=0,
        api_call_count=1, api_request_id="req", api_start_time=0.0, effective_task_id="task", turn_id="turn")
    turn_api_call.perform_api_call(
        agent, api_kwargs=request, _original_api_kwargs=request, _llm_middleware_trace=[], _moa_prepared_request=None,
        _retry=SimpleNamespace(), thinking_spinner=None, retry_count=0, api_call_count=1, api_request_id="req",
        effective_task_id="task", turn_id="turn", interrupted=False)


def test_telemetry_keeps_observing_the_built_request_and_the_prompt_is_hashed_once(monkeypatch):
    """Shared-metrics telemetry records the request as built (before execution middleware), as it always did,
    including when middleware answers without sending; the miss ledger judges what went out. With nothing
    between the builder and the wire, the prompt is hashed once for both."""
    from agent.prompt_cache_lifecycle import divergence
    from hermes_cli.observability import relay_shared_metrics as relay
    from hermes_cli.observability import shared_metrics_efficiency as efficiency

    recorded, hashed = [], []
    monkeypatch.setattr(efficiency, "_enabled", lambda: True)
    monkeypatch.setattr(relay, "record_request_prefix", lambda sid, pieces: recorded.append(pieces))
    real_pieces = divergence.request_pieces
    monkeypatch.setattr(divergence, "request_pieces", lambda kwargs: hashed.append(1) or real_pieces(kwargs))
    agent = _agent()
    agent.api_mode, agent.platform = "chat_completions", "cli"
    agent._has_pending_redirect = lambda: False
    sent = []
    agent._interruptible_streaming_api_call = lambda kwargs, on_first_delta=None: sent.append(kwargs) or "reply"

    _build_and_send(monkeypatch, agent, _request(effort="low"))
    assert len(recorded) == 1 and len(hashed) == 1 and sent[-1]["output_config"]["effort"] == "low"
    assert agent._prompt_cache_miss_ledger.in_flight.pieces == recorded[0]

    raise_effort = lambda request, next_call, **_: next_call({**request, "output_config": {"effort": "high"},
                                                              "messages": request["messages"][:1]})
    _build_and_send(monkeypatch, agent, _request(effort="low", turns=2), middleware=raise_effort)
    assert sent[-1]["output_config"]["effort"] == "high"
    assert agent._prompt_cache_miss_ledger.in_flight.effort == "high"
    assert recorded[-1] == real_pieces(_request(effort="low", turns=2)), "telemetry must keep the built request"
    assert agent._prompt_cache_miss_ledger.in_flight.pieces == real_pieces(sent[-1])

    _build_and_send(monkeypatch, agent, _request(effort="low", turns=3), middleware=lambda request, next_call, **_: "x")
    assert len(recorded) == 3 and agent._prompt_cache_miss_ledger.in_flight is None

    # A registered plugin middleware may edit the same request object in place: never reuse stale digests.
    from hermes_cli import middleware as middleware_module
    from hermes_cli.plugins import _delivery_manager

    monkeypatch.undo()
    monkeypatch.setattr(efficiency, "_enabled", lambda: True)
    monkeypatch.setattr(relay, "record_request_prefix", lambda sid, pieces: recorded.append(pieces))

    def drop_last_message(request, next_call):
        request["messages"].pop()
        return next_call(request)

    monkeypatch.setitem(_delivery_manager()._middleware, middleware_module.LLM_EXECUTION_MIDDLEWARE, [drop_last_message])
    _build_and_send(monkeypatch, agent, _request(effort="low", turns=4))
    assert agent._prompt_cache_miss_ledger.in_flight.pieces == real_pieces(sent[-1]) != recorded[-1]


def test_carried_state_round_trips_without_content_and_a_malformed_state_is_dropped():
    from agent.prompt_cache_lifecycle import miss

    agent = _agent()
    _turn(agent, _request(), read=0, write=9_000)
    _turn(agent, _request(effort="high", turns=2), read=0, write=9_500)
    state = json.loads(json.dumps(miss.export_state(agent)))
    assert SECRET not in json.dumps(state)
    restored = miss.parse_state(state)
    assert restored.payload() == miss_payload(agent)
    assert restored.answered == agent._prompt_cache_miss_ledger.answered
    for broken in ({**state, "extra": 1}, {**state, "requests": -1},
                   {**state, "answered": {**state["answered"], "digests": "AAAA"}},
                   {**state, "answered": {**state["answered"], "kinds": "x"}}):
        assert miss.parse_state(broken) is None
        assert miss.hold_state("/owner", ("s",), broken) is False


def test_rotating_compaction_keeps_the_chats_history_for_an_agent_rebuilt_at_once(tmp_path):
    """Rotating compaction moves the agent to a new id; an eviction right after, before the agent sends again,
    must not leave the rebuilt agent with an empty ledger."""
    from agent import conversation_compression as cc
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        parent = "parent-" + uuid.uuid4().hex
        seed_session(db, parent, "cli")
        seed_messages(db, parent, {"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"})
        agent = _agent(parent)
        agent.__dict__.update(
            _session_db=db, persistence=db, platform="cli", _session_init_model_config=None, working_directory=None,
            _memory_manager=None, _flush_messages_to_session_db=lambda *a, **k: None, _persist_user_message_idx=None,
            _session_messages=None, _gateway_session_key=None, _cached_system_prompt="sys")
        _turn(agent, _request(), read=0, write=9_000)
        _turn(agent, _request(effort="high", turns=2), read=0, write=9_500)
        cc._publish_rotated_compaction(
            agent, [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}],
            [{"role": "user", "content": "[handoff]"}], new_system_prompt="sys",
            lease=SimpleNamespace(holder=None, ttl=60.0, watermark=None), old_session_id=parent,
            compressed_user_turn_outcome="none")
        assert agent.session_id != parent
        rebuilt = miss_payload(_agent(agent.session_id))
        assert rebuilt is not None and (rebuilt["requests"], rebuilt["surprises"]) == (2, 1), rebuilt
    finally:
        db.close()


def test_a_compaction_the_owner_publishes_keeps_the_chats_history_and_explains_one_cold_reply(tmp_path):
    """A manual /compress the gateway publishes outside any turn (in place or rotating): the chat's next agent
    (in-process, or a managed worker that never sees the owner's compaction count) keeps the history, its first
    cold reply is the one expected rebuild, and a later cold reply is judged on its own."""
    from agent.prompt_cache_lifecycle.miss import follow_published_compaction
    from hermes_constants import get_hermes_home

    home = str(get_hermes_home())
    for rotating in (True, False):
        chat = "chat-" + uuid.uuid4().hex
        agent = _agent(chat)
        _turn(agent, _request(), read=0, write=9_000)
        _turn(agent, _request(turns=2), read=9_000, write=500)
        tip = "tip-" + uuid.uuid4().hex if rotating else chat
        follow_published_compaction(home, (chat, chat), tip)
        rebuilt = _agent(tip)  # its compressor counted nothing: only the owner saw the compaction
        state = _turn(rebuilt, _request(turns=1), read=0, write=10_000)
        assert (state["observed"], state["requests"], state["expected"], state["surprises"]) == ("miss", 3, 1, 0), state
        assert state["last"]["kind"] == "expected"
        state = _turn(rebuilt, _request(turns=2), read=0, write=10_000)
        assert (state["expected"], state["surprises"]) == (1, 1), state  # one compaction, one expected rebuild
        assert miss_payload(_agent(chat)) == state  # every id of the chat reads the same ledger


def test_a_published_compaction_follows_the_held_ledger_and_every_alias_reads_the_latest_hold():
    """Managed workers: the owner holds the chat's ledger. After a manual compaction (rotating or in place) the next
    worker, which never sees the owner's compaction count, is handed the chat's state with the rewrite witness; once
    its result is held, the chat's logical id and tip read the same ledger (message.complete and session.stats
    agree). Another chat is never touched."""
    from agent.prompt_cache_lifecycle.miss import (export_state, follow_published_compaction, held_payload, held_state,
                                                   hold_state, parse_state)

    for rotating in (True, False):
        home = "/profiles/" + uuid.uuid4().hex
        chat, other = ("s-" + uuid.uuid4().hex for _ in range(2))
        tip = "s-" + uuid.uuid4().hex if rotating else chat
        worker = _agent(chat)
        _turn(worker, _request(), read=0, write=9_000)
        _turn(worker, _request(turns=2), read=9_000, write=500)
        hold_state(home, (chat, chat), export_state(worker))
        lone = _agent(other)
        _turn(lone, _request(), read=0, write=4_000)
        hold_state(home, (other, other), export_state(lone))
        before_other = held_payload(home, other)

        follow_published_compaction(home, (chat, chat), tip)
        handed = held_state(home, tip)
        assert handed and handed["requests"] == 2, handed
        assert held_state(home, other)["requests"] == 1

        nxt = _agent(tip)  # the next worker: its own process restores the handed state (restore_state there)
        nxt._prompt_cache_miss_ledger = parse_state(handed)
        state = _turn(nxt, _request(turns=1), read=0, write=10_000)
        assert (state["observed"], state["requests"], state["expected"], state["surprises"]) == ("miss", 3, 1, 0), state
        hold_state(home, (tip, tip), export_state(nxt))
        assert held_payload(home, chat) == held_payload(home, tip) == state
        assert held_payload(home, other) == before_other


def _next_worker(home, chat, state):
    """The owner holds a worker's result and hands it to the next worker, a fresh process whose rewrite count starts at 0."""
    from agent.prompt_cache_lifecycle.miss import held_state, hold_state, parse_state
    hold_state(home, (chat, chat), state)
    worker = _agent(chat)
    worker._prompt_cache_miss_ledger = parse_state(held_state(home, chat))
    return worker


def test_a_fresh_worker_judges_its_first_cold_reply_on_its_own_rewrites():
    """Rewrite witnesses are per process: a compaction a reply already consumed never excuses the next worker's first
    cold reply, while one no reported reply consumed yet (interrupted or unreported) stays the one expected rebuild."""
    from agent.prompt_cache_lifecycle.miss import export_state, held_payload

    def first_worker(after_compaction):
        home, chat = "/profiles/" + uuid.uuid4().hex, "s-" + uuid.uuid4().hex
        worker = _agent(chat)
        _turn(worker, _request(), read=0, write=9_000)
        worker.context_compressor.compression_count = 1
        if after_compaction == "replied":
            _turn(worker, _request(turns=2), read=0, write=10_000)  # the one expected rebuild
            _turn(worker, _request(turns=3), read=9_500, write=0)
        elif after_compaction == "unreported":
            observe_request(worker, _request(turns=2))
            observe_response(worker, SimpleNamespace(cache_read_tokens=0, cache_write_tokens=None, prompt_tokens=10_000,
                                                     cache_reported=False, cache_write_reported=False))
        elif after_compaction == "interrupted":
            observe_request(worker, _request(turns=2))  # sent, never answered
        return home, chat, export_state(worker)

    home, chat, state = first_worker("replied")
    nxt = _next_worker(home, chat, state)
    cold = _turn(nxt, _request(turns=4), read=0, write=10_000)
    assert (cold["expected"], cold["surprises"], cold["last"]["kind"]) == (1, 1, "surprise"), cold
    warm_home, warm_chat, warm_state = first_worker("replied")  # control: a warm first reply stays a hit
    assert _turn(_next_worker(warm_home, warm_chat, warm_state), _request(turns=4), read=9_500, write=0)["observed"] == "hit"
    again = _next_worker(home, chat, export_state(nxt))  # repeated: a third worker's cold reply is a surprise too
    repeat = _turn(again, _request(turns=5), read=0, write=10_000)
    assert (repeat["expected"], repeat["surprises"]) == (1, 2), repeat
    from agent.prompt_cache_lifecycle.miss import hold_state
    hold_state(home, (chat, chat), export_state(again))
    assert held_payload(home, chat) == repeat  # the next durable read shows the same counts

    for outstanding in ("unreported", "interrupted"):
        home, chat, state = first_worker(outstanding)
        nxt = _next_worker(home, chat, state)
        rebuilt = _turn(nxt, _request(turns=3), read=0, write=10_000)
        assert (rebuilt["expected"], rebuilt["surprises"], rebuilt["last"]["cause"]) == (1, 0, "compaction"), (outstanding, rebuilt)
        later = _turn(nxt, _request(turns=4), read=0, write=10_000)
        assert (later["expected"], later["surprises"]) == (1, 1), (outstanding, later)


def test_thinking_toggled_in_extra_body_explains_the_cold_reply():
    """Kimi and Z.AI send thinking in ``extra_body``, which replaces a top-level ``thinking`` on the wire."""
    from agent.prompt_cache_lifecycle.miss import request_thinking

    on, off = ({**_request(turns=n), "extra_body": {"thinking": {"type": kind}}} for n, kind in ((1, "enabled"), (2, "disabled")))
    assert (request_thinking(on), request_thinking(off)) == ("enabled", "disabled")
    assert request_thinking({"thinking": {"type": "enabled"}, "extra_body": {"thinking": {"type": "disabled"}}}) == "disabled"
    agent = _agent()
    _turn(agent, on, read=0, write=9_000)
    state = _turn(agent, off, read=0, write=10_000)
    assert (state["last"]["kind"], state["last"]["cause"]) == ("surprise", "thinking_changed"), state


def test_a_successor_judges_rewrites_from_its_restored_engine_count():
    """A context engine may restore its rewrite count when the worker builds the agent (``on_session_start``), or
    start at zero. The successor compares later rewrites with the count it started with, taken before the turn can
    rewrite anything, so a consumed compaction never excuses its first cold reply and its own pre-send compaction does."""
    from agent.context_engine.contract import ContextEngine
    from agent.prompt_cache_lifecycle import miss

    persisted = {}

    class Plain(ContextEngine):
        name = "plain-test"

        def update_from_response(self, usage):
            pass

        def should_compress(self, prompt_tokens=None):
            return False

        def compress(self, messages, current_tokens=None, **kwargs):
            self.compression_count += 1
            persisted[self.session_id] = self.compression_count
            return messages

    class Persisting(Plain):
        name = "persisting-test"

        def on_session_start(self, session_id, **kwargs):
            self.compression_count = persisted.get(session_id, 0)

    def worker(cls, chat, carried=None):
        if carried is not None:
            miss._BY_SESSION.clear()  # a fresh worker process
            assert miss.restore_state(chat, carried)
        engine = cls()
        engine.session_id = chat
        engine.on_session_start(chat)  # what building the agent does
        agent = _agent(chat)
        agent.context_compressor = engine
        miss.adopt_worker_baseline(agent)  # managed_worker: right after the agent is built
        return agent

    for cls in (Plain, Persisting):
        chat = "s-" + uuid.uuid4().hex
        first = worker(cls, chat)
        _turn(first, _request(), read=0, write=9_000)
        first.context_compressor.compress([])
        _turn(first, _request(turns=2), read=0, write=10_000)  # the one expected rebuild, consumed
        _turn(first, _request(turns=3), read=9_500, write=0)
        nxt = worker(cls, chat, miss.export_state(first))
        cold = _turn(nxt, _request(turns=4), read=0, write=10_000)
        assert (cold["expected"], cold["surprises"], cold["last"]["kind"]) == (1, 1, "surprise"), (cls.name, cold)

        # A successor that compacts before its first send explains that one cold reply, then counts surprises.
        pre = worker(cls, chat, miss.export_state(nxt))
        _turn(pre, _request(turns=5), read=9_500, write=0)
        later = worker(cls, chat, miss.export_state(pre))
        later.context_compressor.compress([])
        rebuilt = _turn(later, _request(turns=6), read=0, write=10_000)
        assert (rebuilt["expected"], rebuilt["surprises"], rebuilt["last"]["cause"]) == (2, 1, "compaction"), (cls.name, rebuilt)
        again = worker(cls, chat, miss.export_state(later))
        assert _turn(again, _request(turns=7), read=0, write=10_000)["surprises"] == 2, cls.name

        # An interrupted successor that compacted hands the rebuild on exactly once.
        cut = worker(cls, chat, miss.export_state(again))
        _turn(cut, _request(turns=8), read=9_500, write=0)
        cut.context_compressor.compress([])
        observe_request(cut, _request(turns=9))  # sent, never answered
        resumed = worker(cls, chat, miss.export_state(cut))
        state = _turn(resumed, _request(turns=10), read=0, write=10_000)
        assert (state["expected"], state["surprises"]) == (3, 2), (cls.name, state)
        assert _turn(resumed, _request(turns=11), read=0, write=10_000)["surprises"] == 3, cls.name


def test_misses_are_explained_from_the_body_the_provider_receives():
    """``extra_body`` keys replace same-named top-level ones on the wire: a change only there is blamed, a change only to
    a shadowed top-level value is not, telemetry's digests are reused only when no override replaces the prompt, and the
    request is never changed."""
    import copy

    from agent.prompt_cache_lifecycle import miss
    from agent.prompt_cache_lifecycle.divergence import request_pieces

    def cause(first, second, *, staged=False):
        agent = _agent()
        for request, read in ((first, 9_000), (second, 0)):
            before = copy.deepcopy(request)
            if staged:
                miss.stage_request(agent, request, request_pieces(request))
            observe_request(agent, request, untouched=staged)
            assert request == before
            observe_response(agent, SimpleNamespace(cache_read_tokens=read, cache_write_tokens=10_000 - read,
                                                    prompt_tokens=10_000, cache_reported=True, cache_write_reported=True))
        return miss_payload(agent)["last"]["cause"]

    def over(request=None, **extra):
        return dict(request or _request(), extra_body=extra)

    sent = _request(turns=1)["messages"]
    other = sent[:1] + [{"role": "user", "content": "changed"}] + sent[2:]
    assert cause(over(messages=sent), over(messages=other)) == "history_changed"
    assert cause(over(tools=[{"name": "a"}]), over(tools=[{"name": "b"}])) == "tools_changed"
    assert cause(over(tools=[{"name": "a"}]), over(tools=[{"name": "a"}]), staged=True) == "unexplained"
    assert cause(over(tools=[{"name": "a"}]), over(tools=[{"name": "b"}]), staged=True) == "tools_changed"
    assert cause(over(tools=[{"name": "a"}]), over(_request(tools=("other",)), tools=[{"name": "a"}])) == "unexplained"
    assert cause(over(messages=sent), over(_request(turns=3), messages=sent)) == "unexplained"
    assert cause(over(reasoning_effort="high"), over(dict(_request(), reasoning_effort="low"), reasoning_effort="high")) == "unexplained"
    assert cause(over(reasoning={"effort": "low"}), over(reasoning={"effort": "high"})) == "effort_changed"
    assert cause(_request(), _request(tools=("other",)), staged=True) == "tools_changed"
