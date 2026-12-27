"""A held stream receipt is booked on the caller after the dispatch route may have changed (a /model
mid-request, a new route task). ``record_response_usage(receipt_route=..., receipt_task=...)`` books it
under the route and task captured at dispatch, and leaves pending MoA advisor spend for its own owner."""
from types import SimpleNamespace


def _agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from run_agent import AIAgent
    return AIAgent(api_key="k", base_url="https://inference-api.nousresearch.com/v1", provider="nous",
                   api_mode="chat_completions", model="anthropic/claude-fable-5.1", session_id="t", platform="cli",
                   quiet_mode=True, skip_context_files=True, skip_memory=True, save_trajectories=False,
                   enabled_toolsets=["file"])


class _DuckMoA:
    """Non-MoAClient facade with pending advisor spend (the duck-typed accounting path)."""

    def __init__(self):
        self.consumed = 0

    def consume_reference_usage(self):
        self.consumed += 1
        return None, None


def test_receipt_books_under_dispatch_route_and_task(tmp_path, monkeypatch):
    from agent import turn_usage

    queued = []
    pricing_calls = []
    orig_cost = turn_usage.usage_cost_or_unknown

    def _capture_cost(model, usage, **kw):
        pricing_calls.append((model, kw.get("provider"), kw.get("base_url"), kw.get("api_key")))
        return orig_cost(model, usage, **kw)

    monkeypatch.setattr(turn_usage, "queue_usage", lambda _agent, **kw: queued.append(kw))
    monkeypatch.setattr(turn_usage, "usage_cost_or_unknown", _capture_cost)
    a = _agent(tmp_path, monkeypatch)
    try:
        a._session_db, a._session_db_created = object(), True
        moa = _DuckMoA()
        a.client = moa
        # The live route moved on after the request was dispatched (including new credentials).
        a.model, a.provider, a.base_url, a.api_key, a._turn_route_task = (
            "other/model", "openrouter", "https://or.example/v1", "new-route-secret-key", "later"
        )
        usage = SimpleNamespace(prompt_tokens=40, completion_tokens=2, total_tokens=42,
                                prompt_tokens_details=None, completion_tokens_details=None)
        turn_usage.record_response_usage(
            a, SimpleNamespace(usage=usage, id=None, model="anthropic/claude-fable-5.1"),
            messages=[{"role": "user", "content": "hi"}], api_call_count=1, api_duration=0.1,
            compression_attempts=0, max_compression_attempts=3, accepted=False,
            receipt_route=("anthropic/claude-fable-5.1", "nous", "https://inference-api.nousresearch.com/v1",
                           "chat_completions"),
            receipt_task="voice",
        )
        totals = (a.session_api_calls, a.session_prompt_tokens, a.session_completion_tokens)
        consumed = moa.consumed  # before close(), which retires the facade
    finally:
        a._session_db = None
        a.close()

    assert totals == (1, 40, 2)
    assert consumed == 0
    assert len(queued) == 1
    assert pricing_calls == [
        ("anthropic/claude-fable-5.1", "nous", "https://inference-api.nousresearch.com/v1", "")
    ]
    kw = queued[0]
    assert (kw["model"], kw["billing_provider"], kw["billing_base_url"], kw["task"]) == (
        "anthropic/claude-fable-5.1", "nous", "https://inference-api.nousresearch.com/v1", "voice")


def test_live_booking_still_reads_the_agent_route(tmp_path, monkeypatch):
    from agent import turn_usage

    queued = []
    pricing_calls = []
    orig_cost = turn_usage.usage_cost_or_unknown

    def _capture_cost(model, usage, **kw):
        pricing_calls.append((model, kw.get("provider"), kw.get("base_url"), kw.get("api_key")))
        return orig_cost(model, usage, **kw)

    monkeypatch.setattr(turn_usage, "queue_usage", lambda _agent, **kw: queued.append(kw))
    monkeypatch.setattr(turn_usage, "usage_cost_or_unknown", _capture_cost)
    a = _agent(tmp_path, monkeypatch)
    try:
        a._session_db, a._session_db_created = object(), True
        moa = _DuckMoA()
        a.client = moa
        a._turn_route_task = "voice"
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=1, total_tokens=11,
                                prompt_tokens_details=None, completion_tokens_details=None)
        turn_usage.record_response_usage(
            a, SimpleNamespace(usage=usage, id=None, model="anthropic/claude-fable-5.1"),
            messages=[{"role": "user", "content": "hi"}], api_call_count=1, api_duration=0.1,
            compression_attempts=0, max_compression_attempts=3,
        )
        consumed = moa.consumed
    finally:
        a._session_db = None
        a.close()

    assert consumed == 1
    assert pricing_calls == [
        ("anthropic/claude-fable-5.1", "nous", "https://inference-api.nousresearch.com/v1", "k")
    ]
    assert (queued[0]["model"], queued[0]["billing_provider"], queued[0]["task"]) == (
        "anthropic/claude-fable-5.1", "nous", "voice")


def test_partial_stream_stub_settles_once_through_outer_accounting_across_all_paths(tmp_path, monkeypatch):
    """End-to-end across real check_api_response + redirect accounting:
    1) Metered transport drop + live route/MoA switch -> booked ONCE under dispatch route, 0 live MoA.
    2) Metered clean-EOF truncated tool call -> booked ONCE (no double-booking).
    3) Redirect-style record_response_usage() on an already-settled stub -> no-op.
    4) Unmetered transport drop (no usage trailer) -> ordinary single usage-less call booking.
    """
    import inspect
    import time
    import httpx
    from agent import turn_response_check as check, turn_usage
    from hermes_constants import PARTIAL_STREAM_STUB_ID

    class _StopAtRecovery(Exception):
        pass

    def _run_outer_check(agent, resp):
        kw = {k: None for k in inspect.signature(check.check_api_response).parameters if k != "agent"}
        kw.update(
            response=resp, api_start_time=time.time(), messages=[], api_call_count=1,
            compression_attempts=0, max_compression_attempts=3,
        )
        try:
            check.check_api_response(agent, **kw)
        except _StopAtRecovery:
            pass

    monkeypatch.setattr(check, "recover_from_truncation", lambda *_a, **_kw: (_ for _ in ()).throw(_StopAtRecovery()))

    # Case 1: Metered transport failure after visible text + mid-stream route & MoA switch
    queued = []
    monkeypatch.setattr(turn_usage, "queue_usage", lambda _agent, **kw: queued.append(kw))
    a = _agent(tmp_path, monkeypatch)
    try:
        a._session_db, a._session_db_created = object(), True
        a._turn_route_task = "voice"
        a.stream_delta_callback = lambda _t: None
        moa = _DuckMoA()

        def _create_drop(**_kw):
            def _gen():
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="hello", reasoning_content=None, tool_calls=None), finish_reason=None)],
                    usage=None, model="anthropic/claude-fable-5.1",
                )
                yield SimpleNamespace(
                    choices=[],
                    usage=SimpleNamespace(prompt_tokens=30, completion_tokens=5, total_tokens=35,
                                          prompt_tokens_details=None, completion_tokens_details=None),
                    model="anthropic/claude-fable-5.1",
                )
                a.model, a.provider, a.base_url, a.api_key, a._turn_route_task = (
                    "other/model", "openrouter", "https://or.example/v1", "other-key", "later"
                )
                a.client = moa
                raise httpx.ReadError("drop")

            return _gen()

        monkeypatch.setattr(a, "_create_request_openai_client",
                            lambda **kw: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create_drop)), close=lambda: None))
        monkeypatch.setattr(a, "_close_request_openai_client", lambda c, **kw: None)
        stub = a._interruptible_streaming_api_call({"model": "anthropic/claude-fable-5.1", "messages": []})
        _run_outer_check(a, stub)
        # Case 3: Redirect-style record_response_usage() on the same settled stub is also a no-op
        turn_usage.record_response_usage(
            a, stub, messages=[], api_call_count=1, api_duration=0.1,
            compression_attempts=0, max_compression_attempts=3, accepted=False,
        )
        totals1 = (a.session_api_calls, a.session_prompt_tokens, a.session_completion_tokens)
        consumed1 = moa.consumed
    finally:
        a._session_db = None
        a.close()

    assert stub.id == PARTIAL_STREAM_STUB_ID
    assert stub.usage is not None and stub.usage.prompt_tokens == 30  # preserved for truncation headroom checks
    assert totals1 == (1, 30, 5)
    assert consumed1 == 0
    assert len(queued) == 1
    assert (queued[0]["model"], queued[0]["billing_provider"], queued[0]["billing_base_url"], queued[0]["task"]) == (
        "anthropic/claude-fable-5.1", "nous", "https://inference-api.nousresearch.com/v1", "voice")

    # Case 2: Metered clean EOF with incomplete tool arguments -> booked ONCE, no double-booking
    queued.clear()
    a2 = _agent(tmp_path, monkeypatch)
    try:
        a2._session_db, a2._session_db_created = object(), True
        a2._turn_route_task = "voice"
        a2.stream_delta_callback = lambda _t: None

        def _create_clean_eof(**_kw):
            def _gen():
                tc = SimpleNamespace(index=0, id="call_1", type="function",
                                     function=SimpleNamespace(name="write_file", arguments='{"path":"x.txt","content":"hel'))
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content=None, reasoning_content=None, tool_calls=[tc]), finish_reason=None)],
                    usage=None, model="anthropic/claude-fable-5.1",
                )
                yield SimpleNamespace(
                    choices=[],
                    usage=SimpleNamespace(prompt_tokens=30, completion_tokens=5, total_tokens=35,
                                          prompt_tokens_details=None, completion_tokens_details=None),
                    model="anthropic/claude-fable-5.1",
                )

            return _gen()

        monkeypatch.setattr(a2, "_create_request_openai_client",
                            lambda **kw: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create_clean_eof)), close=lambda: None))
        monkeypatch.setattr(a2, "_close_request_openai_client", lambda c, **kw: None)
        stub2 = a2._interruptible_streaming_api_call({"model": "anthropic/claude-fable-5.1", "messages": []})
        _run_outer_check(a2, stub2)
        totals2 = (a2.session_api_calls, a2.session_prompt_tokens, a2.session_completion_tokens)
    finally:
        a2._session_db = None
        a2.close()

    assert stub2.id == PARTIAL_STREAM_STUB_ID
    assert stub2.usage is not None and stub2.usage.prompt_tokens == 30  # preserved for truncation headroom checks
    assert totals2 == (1, 30, 5)
    assert len(queued) == 1

    # Case 4: Unmetered partial stub (no usage trailer) retains ordinary single-call accounting
    queued.clear()
    a3 = _agent(tmp_path, monkeypatch)
    try:
        a3._session_db, a3._session_db_created = object(), True
        a3.stream_delta_callback = lambda _t: None

        def _create_unmetered(**_kw):
            def _gen():
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="hello", reasoning_content=None, tool_calls=None), finish_reason=None)],
                    usage=None, model="anthropic/claude-fable-5.1",
                )
                raise httpx.ReadError("drop")

            return _gen()

        monkeypatch.setattr(a3, "_create_request_openai_client",
                            lambda **kw: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create_unmetered)), close=lambda: None))
        monkeypatch.setattr(a3, "_close_request_openai_client", lambda c, **kw: None)
        stub3 = a3._interruptible_streaming_api_call({"model": "anthropic/claude-fable-5.1", "messages": []})
        _run_outer_check(a3, stub3)
        totals3 = (a3.session_api_calls, a3.session_prompt_tokens, a3.session_completion_tokens)
    finally:
        a3._session_db = None
        a3.close()

    assert stub3.id == PARTIAL_STREAM_STUB_ID
    assert totals3 == (1, 0, 0)
    assert len(queued) == 1


def test_held_receipt_does_not_mutate_live_prompt_cache_clock_and_wire_attr_cannot_spoof_settled(tmp_path, monkeypatch):
    """Held receipts with cached tokens must not touch a switched route's prompt-cache clock,
    and an arbitrary provider response carrying _usage_already_settled='false'/True is still booked."""
    from agent import turn_usage

    queued = []
    monkeypatch.setattr(turn_usage, "queue_usage", lambda _agent, **kw: queued.append(kw))
    a = _agent(tmp_path, monkeypatch)
    try:
        a._session_db, a._session_db_created = object(), True
        a.model, a.provider, a.base_url = "other/model", "openrouter", "https://or.example/v1"
        a.client = _DuckMoA()
        cached_usage = SimpleNamespace(
            prompt_tokens=40, completion_tokens=5, total_tokens=45,
            prompt_tokens_details=SimpleNamespace(cached_tokens=32),
            completion_tokens_details=None,
        )
        turn_usage.record_response_usage(
            a, SimpleNamespace(usage=cached_usage, id=None, model="openai/gpt-4o"),
            messages=[], api_call_count=1, api_duration=0.1,
            compression_attempts=0, max_compression_attempts=3, accepted=False,
            receipt_route=("openai/gpt-4o", "openai", "https://api.openai.com/v1", "chat_completions"),
            receipt_task="voice",
        )
        clock_after_receipt = getattr(a, "_prompt_cache_clock", None)
        last_event = getattr(clock_after_receipt, "last_event", None) if clock_after_receipt is not None else None

        # Arbitrary provider response with wire-preserved _usage_already_settled='false' or True MUST still book.
        spoofed = SimpleNamespace(
            id="chatcmpl-123", _usage_already_settled="false",
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12,
                                  prompt_tokens_details=None, completion_tokens_details=None),
            model="other/model",
        )
        turn_usage.record_response_usage(
            a, spoofed, messages=[], api_call_count=2, api_duration=0.1,
            compression_attempts=0, max_compression_attempts=3,
        )
        calls = a.session_api_calls
    finally:
        a._session_db = None
        a.close()

    assert last_event is None
    assert calls == 2
    assert len(queued) == 2


def test_held_receipt_preserves_one_hour_cache_write_pricing_without_mutating_clock(tmp_path, monkeypatch):
    """Held receipts with declared 1h cache writes price identically to live responses
    while leaving a switched route's prompt-cache clock untouched."""
    from agent import turn_usage
    from agent.prompt_cache_clock import requested_cache_tier

    captured_usages = []
    orig_cost = turn_usage.usage_cost_or_unknown

    def _capture_cost(model, usage, **kw):
        captured_usages.append(usage)
        return orig_cost(model, usage, **kw)

    monkeypatch.setattr(turn_usage, "queue_usage", lambda _agent, **kw: None)
    monkeypatch.setattr(turn_usage, "usage_cost_or_unknown", _capture_cost)
    a = _agent(tmp_path, monkeypatch)
    try:
        a._session_db, a._session_db_created = object(), True
        a.model, a.provider, a.base_url = "other/model", "nous", "https://inference-api.nousresearch.com/v1"
        payload = {
            "model": "anthropic/claude-sonnet-4",
            "messages": [{"role": "system", "content": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}],
        }
        tier = requested_cache_tier(
            payload, provider="openrouter", base_url="https://openrouter.ai/api/v1",
            api_mode="chat_completions", model="anthropic/claude-sonnet-4",
        )
        assert tier == "1h"
        usage = SimpleNamespace(
            prompt_tokens=1_000_000, completion_tokens=10, total_tokens=1_000_010,
            prompt_tokens_details=SimpleNamespace(cached_tokens=0, cache_write_tokens=1_000_000),
            completion_tokens_details=None,
        )
        turn_usage.record_response_usage(
            a, SimpleNamespace(usage=usage, id=None, model="anthropic/claude-sonnet-4"),
            messages=[], api_call_count=1, api_duration=0.1,
            compression_attempts=0, max_compression_attempts=3, accepted=False,
            receipt_route=("anthropic/claude-sonnet-4", "openrouter", "https://openrouter.ai/api/v1", "chat_completions"),
            receipt_task="voice", receipt_write_tier=tier,
        )
        clock = getattr(a, "_prompt_cache_clock", None)
        last_event = getattr(clock, "last_event", None) if clock is not None else None
    finally:
        a._session_db = None
        a.close()

    assert last_event is None
    assert len(captured_usages) == 1
    assert captured_usages[0].cache_write_by_ttl == (("1h", 1_000_000),)
