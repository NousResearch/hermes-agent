"""Session /model overrides must attach credential_pool for 402 rotation."""

from __future__ import annotations

from unittest.mock import MagicMock

from gateway.run import GatewayRunner, _credential_pool_for_provider


def test_fast_session_override_includes_credential_pool(monkeypatch):
    runner = object.__new__(GatewayRunner)
    runner._session_model_overrides = {
        "sess-1": {
            "model": "kimi-k2.7",
            "provider": "custom:hyper",
            "api_key": "sk-test",
            "base_url": "https://hyper.charm.land/v1",
            "api_mode": "chat_completions",
        },
    }
    fake_pool = object()

    monkeypatch.setattr(
        "gateway.run._resolve_gateway_model",
        lambda _uc=None: "default-model",
    )
    monkeypatch.setattr(
        "gateway.run._credential_pool_for_provider",
        lambda provider, *_model: fake_pool if provider == "custom:hyper" else None,
    )

    model, runtime = runner._resolve_session_agent_runtime(session_key="sess-1")

    assert model == "kimi-k2.7"
    assert runtime.get("credential_pool") is fake_pool


def test_reattached_pool_is_selected_for_the_session_model_not_the_default(monkeypatch):
    """#132232: the pool a /model session re-attaches is resolved for the session's model; resolved for
    config's default, accounts benched only for the default vanish from the session's rotation."""
    seen: list = []

    def resolver(provider, target_model=None):
        seen.append((provider, target_model))
        return {"credential_pool": f"pool-for-{target_model}"}

    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs_for_provider", resolver)
    monkeypatch.setattr("gateway.run._resolve_gateway_model", lambda _uc=None: "benched-default")
    runner = object.__new__(GatewayRunner)
    runner._session_model_overrides = {"sess-1": {
        "model": "allowed-override", "provider": "openai-codex", "api_key": "sk-session",
        "base_url": "https://chatgpt.com/backend-api/codex", "api_mode": "codex_responses"}}

    _, runtime = runner._resolve_session_agent_runtime(session_key="sess-1")
    _, cached = runner._apply_session_model_override("sess-1", "benched-default", {})

    assert runtime["credential_pool"] == cached["credential_pool"] == "pool-for-allowed-override"
    assert seen and set(seen) == {("openai-codex", "allowed-override")}
