"""Subagents never inherit the parent's 24h persistent reasoning mode."""
from types import SimpleNamespace

from agent.subagents.config import ResolvedReasoning, _child_reasoning, _resolve_child_runtime


def _parent(model="gpt-6.3-astra", effort="persistent"):
    return SimpleNamespace(
        model=model,
        provider="openai-codex",
        requested_provider="openai-codex",
        base_url="https://chatgpt.com/backend-api/codex",
        api_mode="codex_responses",
        reasoning_config={"effort": effort, "enabled": True},
        acp_command=None,
        acp_args=[],
        openrouter_min_coding_score=None,
        max_tokens=None,
        fallback_model=None,
    )


def test_child_never_inherits_parent_persistent_even_on_astra():
    assert _child_reasoning(_parent("gpt-6.3-astra", "persistent"), {}, None) is None
    assert _child_reasoning(_parent("gpt-6.3-astra", "high"), {}, None) == {"effort": "high", "enabled": True}


def test_explicit_delegation_reasoning_effort_is_preserved():
    assert _child_reasoning(_parent(), {"reasoning_effort": "high"}, None) == {"effort": "high", "enabled": True}
    assert _child_reasoning(_parent(), {}, "medium") == {"effort": "medium", "enabled": True}


def test_resolve_child_runtime_drops_persistent_on_non_astra_child(monkeypatch):
    import agent.codex_service_tiers as tiers
    monkeypatch.setattr(tiers, "codex_account_offers_persistent", lambda *a, **k: None)

    kwargs = _resolve_child_runtime(
        _parent("gpt-6.3-astra", "persistent"),
        {},
        "tok",
        model="gpt-6.2-sol",
        override_provider=None,
        override_base_url=None,
        override_api_key=None,
        override_api_mode=None,
        override_acp_command=None,
        override_acp_args=None,
        override_reasoning_effort=ResolvedReasoning({"effort": "persistent", "enabled": True}),
    )
    assert kwargs["reasoning_config"] is None
