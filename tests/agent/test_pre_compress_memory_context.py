"""Behavior contracts for memory-provider context in compression prompts."""

from agent.compaction.context_compressor import ContextCompressor
from tests.fakes.fake_llm_provider import Text


def _make_compressor(fake_llm):
    return ContextCompressor(
        model="test-model",
        config_context_length=200_000,
        threshold_percent=0.80,
        protect_first_n=2,
        protect_last_n=5,
        summary_target_ratio=0.20,
        quiet_mode=True,
        provider="custom",
        base_url=fake_llm.base_url,
        api_key="sk-fake-test",
        api_mode="chat_completions",
    )


def _recorded_prompts(fake_llm):
    return [
        "\n".join(m.get("content") or "" for m in req["messages"])
        for req in fake_llm.aux_requests()
    ]


def test_memory_context_injected_into_initial_summary_prompt_with_focus(fake_llm):
    compressor = _make_compressor(fake_llm)
    turns = [
        {"role": "user", "content": "Fix the auth bug"},
        {"role": "assistant", "content": "Fixed the JWT expiry check."},
    ]
    fake_llm.push_aux(Text("## Goal\nCompaction complete."))

    compressor._generate_summary(
        turns,
        focus_topic="authentication",
        memory_context="User uses JWT tokens with a one-hour expiry.",
    )

    prompts = _recorded_prompts(fake_llm)
    assert len(prompts) == 1
    assert "MEMORY PROVIDER CONTEXT" in prompts[0]
    assert "User uses JWT tokens with a one-hour expiry." in prompts[0]
    assert 'FOCUS TOPIC: "authentication"' in prompts[0]


def test_memory_context_injected_into_iterative_summary_prompt(fake_llm):
    compressor = _make_compressor(fake_llm)
    compressor._previous_summary = "Previous checkpoint."
    turns = [
        {"role": "user", "content": "Continue the migration"},
        {"role": "assistant", "content": "Migration continued."},
    ]
    fake_llm.push_aux(Text("## Goal\nMigration updated."))

    compressor._generate_summary(
        turns,
        memory_context="Checkpoint id: ctx-123",
    )

    prompts = _recorded_prompts(fake_llm)
    assert len(prompts) == 1
    assert "PREVIOUS SUMMARY:\nPrevious checkpoint." in prompts[0]
    assert "MEMORY PROVIDER CONTEXT" in prompts[0]
    assert "Checkpoint id: ctx-123" in prompts[0]


def test_memory_context_is_strictly_redacted_before_summary_llm(fake_llm, monkeypatch):
    compressor = _make_compressor(fake_llm)
    prefix_secret = "sk-" + "b" * 30
    query_secret = "opaque-query-secret"
    userinfo_value = "opaque-userinfo-value"
    hyphen_client_secret = "HYPHEN_CLIENT_SECRET"
    hyphen_access_secret = "HYPHEN_ACCESS_SECRET"
    hyphen_api_secret = "HYPHEN_API_SECRET"
    encoded_hyphen_secret = "ENCODED_HYPHEN_SECRET"
    array_query_secret = "ARRAY_QUERY_SECRET"
    encoded_array_query_secret = "ENCODED_ARRAY_QUERY_SECRET"
    fake_llm.push_aux(Text("## Goal\nCompaction complete."))

    # Prove compaction redaction stays strict even when global log redaction is disabled.
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    compressor._generate_summary(
        [{"role": "user", "content": "Continue"}],
        memory_context=(
            f"api key: {prefix_secret}\n"
            f"callback: https://example.test/cb?token={query_secret}\n"
            f"endpoint: https://user:{userinfo_value}@example.test/private\n"
            f"hyphen-client: /resume?client-secret={hyphen_client_secret}\n"
            f"hyphen-access: /resume?Access-Token={hyphen_access_secret}\n"
            f"hyphen-api: /resume?api-key={hyphen_api_secret}\n"
            f"encoded-hyphen: /resume?client%2Dsecret={encoded_hyphen_secret}\n"
            f"array: /resume?access_token[]={array_query_secret}\n"
            f"encoded-array: /resume?access_token%5B%5D={encoded_array_query_secret}"
        ),
    )

    prompts = _recorded_prompts(fake_llm)
    assert len(prompts) == 1
    prompt = prompts[0]
    assert prefix_secret not in prompt
    assert query_secret not in prompt
    assert userinfo_value not in prompt
    assert hyphen_client_secret not in prompt
    assert hyphen_access_secret not in prompt
    assert hyphen_api_secret not in prompt
    assert encoded_hyphen_secret not in prompt
    assert array_query_secret not in prompt
    assert encoded_array_query_secret not in prompt
    assert "token=***" in prompt
    assert "https://***:***@example.test/private" in prompt
    assert "client-secret=***" in prompt
    assert "Access-Token=***" in prompt
    assert "api-key=***" in prompt
    assert "client%2Dsecret=***" in prompt
    assert "access_token[]=***" in prompt
    assert "access_token%5B%5D=***" in prompt


def test_whitespace_memory_context_is_not_injected(fake_llm):
    compressor = _make_compressor(fake_llm)
    turns = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]
    fake_llm.push_aux(Text("## Goal\nCompaction complete."))

    compressor._generate_summary(turns, memory_context="  \n\t ")

    prompts = _recorded_prompts(fake_llm)
    assert len(prompts) == 1
    assert "MEMORY PROVIDER CONTEXT" not in prompts[0]
