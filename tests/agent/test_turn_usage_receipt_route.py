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
    monkeypatch.setattr(turn_usage, "queue_usage", lambda _agent, **kw: queued.append(kw))
    a = _agent(tmp_path, monkeypatch)
    try:
        a._session_db, a._session_db_created = object(), True
        moa = _DuckMoA()
        a.client = moa
        # The live route moved on after the request was dispatched.
        a.model, a.provider, a.base_url, a._turn_route_task = "other/model", "openrouter", "https://or.example/v1", "later"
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
    kw = queued[0]
    assert (kw["model"], kw["billing_provider"], kw["billing_base_url"], kw["task"]) == (
        "anthropic/claude-fable-5.1", "nous", "https://inference-api.nousresearch.com/v1", "voice")


def test_live_booking_still_reads_the_agent_route(tmp_path, monkeypatch):
    from agent import turn_usage

    queued = []
    monkeypatch.setattr(turn_usage, "queue_usage", lambda _agent, **kw: queued.append(kw))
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
    assert (queued[0]["model"], queued[0]["billing_provider"], queued[0]["task"]) == (
        "anthropic/claude-fable-5.1", "nous", "voice")
