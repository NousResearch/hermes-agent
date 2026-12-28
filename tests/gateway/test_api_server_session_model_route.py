"""A session-pinned model runs on the route persisted with it, not the global provider.

Regression: the Work Inbox starts card chats on ``anthropic/claude-opus-5.5-fast`` via the
``vercel-fast`` provider entry. From the second turn the API server pinned the stored model but
paired it with the global provider (``anthropic``), so every follow-up 404'd at api.anthropic.com.
"""

from types import SimpleNamespace

from gateway.platforms.api_server import APIServerAdapter


def _adapter(monkeypatch, row):
    adapter = object.__new__(APIServerAdapter)
    adapter._session_model_override_for = lambda _key: None
    adapter._recover_or_record_model = lambda model, _rt, _key: model
    applied = []

    def apply(runtime_kwargs, provider, *, target_model, required=False):
        applied.append((provider, target_model))
        runtime_kwargs["provider"] = provider
        return True

    adapter._apply_provider_runtime = apply
    store = SimpleNamespace(sessions=SimpleNamespace(get=lambda _sid: row))
    monkeypatch.setattr("gateway.platforms.api_server_store.adapter_persistence", lambda _a: store)
    return adapter, applied


def _row(model, runtime):
    return SimpleNamespace(model=model, model_config={"gateway_runtime": {**runtime, "model": model}},
                           billing_provider=None, billing_base_url=None)


def _select(adapter, session_model):
    runtime = {"provider": "anthropic"}
    model, *_ = adapter._select_agent_runtime(
        runtime, "claude-opus-5-5", requested_model="anthropic/claude-opus-5.5-fast",
        requested_provider="vercel-fast", route=None, session_model=session_model,
        confirmed_runtime_lock=False, gateway_session_key=None, session_id="api_1")
    return model, runtime["provider"]


def test_pinned_model_runs_on_its_stored_provider(monkeypatch):
    m = "anthropic/claude-opus-5.5-fast"
    adapter, applied = _adapter(monkeypatch, _row(m, {"provider": "vercel-fast", "base_url": "https://ai-gateway.vercel.sh"}))
    assert _select(adapter, m) == (m, "vercel-fast")
    assert applied == [("vercel-fast", m)]


def test_no_stored_route_keeps_the_global_provider(monkeypatch):
    adapter, _applied = _adapter(monkeypatch, None)
    assert _select(adapter, "claude-sonnet-5-5") == ("claude-sonnet-5-5", "anthropic")


def test_route_for_another_model_is_not_borrowed(monkeypatch):
    adapter, _ = _adapter(monkeypatch, _row("other-model", {"provider": "vercel-fast"}))
    assert _select(adapter, "claude-sonnet-5-5")[1] == "anthropic"


def test_session_authority_path_passes_the_session_id():
    """``prepare_api_runtime`` (the path API turns actually take) must hand the session id on,
    or the stored route is never consulted."""
    from gateway import session_api_turn as sat
    seen = {}

    def select(runtime_kwargs, model, **kw):
        seen.update(kw)
        return model, None, None, None

    adapter = SimpleNamespace(_model_routes={}, _select_agent_runtime=select)
    token = sat.api_execution.set({"adapter": adapter, "settings": {"session_model": "m"}, "session_id": "api_1"})
    try:
        sat.prepare_api_runtime("m", {})
    finally:
        sat.api_execution.reset(token)
    assert seen["session_id"] == "api_1"


def test_prepare_api_execution_carries_the_session_id(monkeypatch):
    """The producer side: ``prepare_api_execution`` must put the session id in the execution."""
    from gateway import session_api_turn as sat
    adapter = object()
    monkeypatch.setattr(sat, "check_api_turn", lambda authority, ref, payload: adapter)
    live = object()
    authority = SimpleNamespace(sessions={"api_1": live})
    ref = SimpleNamespace(session_id="api_1")
    payload = {"text": "hi", "api_turn_v1": {"history": [], "settings": {}}}
    execution = sat.prepare_api_execution(authority, ref, payload)
    assert execution["session_id"] == "api_1"
    assert execution["adapter"] is adapter
