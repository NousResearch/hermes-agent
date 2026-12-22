"""Tests for AIAgent provider=meta host-mandated api_mode."""



def test_agent_init_meta_base_url_implies_codex_responses():
    from run_agent import AIAgent

    agent = AIAgent(
        provider="meta",
        base_url="https://api.meta.ai/v1",
        api_key="sk-test-meta",
        model="muse-spark-1.2",
        api_mode=None,
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    assert agent.api_mode == "codex_responses"
    assert agent.provider == "meta"


def test_agent_init_explicit_chat_wins_over_mandate():
    from run_agent import AIAgent

    agent = AIAgent(
        provider="meta",
        base_url="https://api.meta.ai/v1",
        api_key="sk-test-meta",
        model="muse-spark-1.2",
        api_mode="chat_completions",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    assert agent.api_mode == "chat_completions"
    assert agent.provider == "meta"


def test_agent_init_meta_url_case_insensitive():
    from run_agent import AIAgent

    agent = AIAgent(
        provider="meta",
        base_url="https://API.META.AI/v1",
        api_key="sk-test-meta",
        model="muse-spark-1.2",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    assert agent.api_mode == "codex_responses"


def test_agent_init_meta_provider_without_meta_url_falls_through_to_chat_completions(monkeypatch):
    """`provider="meta"` without an api.meta.ai base_url falls through to chat_completions.

    The Meta wire protocol is URL-driven by design so custom OpenAI-compatible
    endpoints configured under `providers.meta` are not broken by forcing Responses API.
    """
    from run_agent import AIAgent

    monkeypatch.setenv("META_API_KEY", "sk-test-meta")

    agent_empty = AIAgent(
        provider="meta",
        base_url="",
        api_key="sk-test-meta",
        model="muse-spark-1.2",
        api_mode=None,
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    assert agent_empty.api_mode == "chat_completions"
    assert agent_empty.provider == "meta"

    agent_custom = AIAgent(
        provider="meta",
        base_url="https://custom.meta.endpoint.internal/v1",
        api_key="sk-test-meta",
        model="muse-spark-1.2",
        api_mode=None,
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    assert agent_custom.api_mode == "chat_completions"
    assert agent_custom.provider == "meta"
