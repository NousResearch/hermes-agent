"""The trajectory summariser must not ship raw secrets to a third party."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from trajectory_compressor import CompressionConfig, TrajectoryCompressor, TrajectoryMetrics

SECRET = "sk-" + "V" * 40
TURNS = f"$ cat .env\nANTHROPIC_API_KEY={SECRET}\nrequest succeeded\n"


def _compressor():
    compressor = TrajectoryCompressor.__new__(TrajectoryCompressor)
    compressor.config = CompressionConfig(
        summarization_model="test-model",
        temperature=0.3,
        summary_target_tokens=100,
        max_retries=1,
    )
    compressor.logger = MagicMock()
    compressor._use_call_llm = False
    compressor.client = MagicMock()
    compressor.client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="[CONTEXT SUMMARY]: ok"))]
    )
    return compressor


def _sent_prompt(compressor) -> str:
    kwargs = compressor.client.chat.completions.create.call_args.kwargs
    return kwargs["messages"][0]["content"]


def test_sync_summary_does_not_send_the_secret():
    compressor = _compressor()
    compressor._generate_summary(TURNS, TrajectoryMetrics())
    assert SECRET not in _sent_prompt(compressor)


def test_async_summary_does_not_send_the_secret():
    compressor = _compressor()
    create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="[CONTEXT SUMMARY]: ok"))]
        )
    )
    client = MagicMock()
    client.chat.completions.create = create
    compressor._get_async_client = MagicMock(return_value=client)
    asyncio.run(compressor._generate_summary_async(TURNS, TrajectoryMetrics()))
    assert SECRET not in create.call_args.kwargs["messages"][0]["content"]


def test_the_surrounding_turn_text_still_reaches_the_model():
    compressor = _compressor()
    compressor._generate_summary(TURNS, TrajectoryMetrics())
    prompt = _sent_prompt(compressor)
    assert "request succeeded" in prompt
    assert "ANTHROPIC_API_KEY" in prompt


@pytest.mark.parametrize("secret", ["sk-" + "V" * 40, "ghp_" + "b" * 36, "xoxb-" + "c" * 24])
def test_common_credential_shapes_are_scrubbed(secret):
    compressor = _compressor()
    compressor._generate_summary(f"leaked: {secret}\n", TrajectoryMetrics())
    assert secret not in _sent_prompt(compressor)


def test_summary_is_still_returned_normally():
    compressor = _compressor()
    result = compressor._generate_summary(TURNS, TrajectoryMetrics())
    assert result.startswith("[CONTEXT SUMMARY]:")


# --- the same guarantee through the public compression calls -----------------


def _over_budget_trajectory():
    """Protected head and tail around a middle whose tool output holds the key."""
    filler = "x" * 400
    return [
        {"from": "system", "value": "You are helpful."},
        {"from": "human", "value": "Check the deployment."},
        {"from": "gpt", "value": "Reading the environment file."},
        {"from": "tool", "value": "first result"},
        {"from": "gpt", "value": f"Next step. {filler}"},
        {"from": "tool", "value": f"ANTHROPIC_API_KEY={SECRET}\nrequest succeeded {filler}"},
        {"from": "gpt", "value": f"Another step. {filler}"},
        {"from": "tool", "value": f"more output {filler}"},
        {"from": "gpt", "value": "Done."},
        {"from": "human", "value": "Thanks."},
    ]


def _public_compressor(monkeypatch):
    # Display redaction switched off by the user must not switch this scrub off.
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    monkeypatch.setattr(TrajectoryCompressor, "_init_tokenizer", lambda self: None)
    monkeypatch.setattr(TrajectoryCompressor, "_init_summarizer", lambda self: None)
    compressor = TrajectoryCompressor(CompressionConfig(
        summarization_model="test-model", summary_target_tokens=20, target_max_tokens=100,
        protect_last_n_turns=2, max_retries=1))
    compressor.tokenizer = SimpleNamespace(encode=lambda text: [0] * (len(text) // 4))
    return compressor


def _reply():
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="[CONTEXT SUMMARY]: ok"))])


def test_compress_trajectory_sends_no_key_to_the_summary_client(monkeypatch):
    compressor = _public_compressor(monkeypatch)
    compressor._use_call_llm = False
    compressor.client = MagicMock()
    compressor.client.chat.completions.create.return_value = _reply()

    compressed, metrics = compressor.compress_trajectory(_over_budget_trajectory())

    assert metrics.was_compressed
    prompt = _sent_prompt(compressor)
    assert SECRET not in prompt
    assert "request succeeded" in prompt
    assert any(turn["value"].startswith("[CONTEXT SUMMARY]:") for turn in compressed)


def test_compress_trajectory_sends_no_key_through_the_provider_router(monkeypatch):
    compressor = _public_compressor(monkeypatch)
    compressor._use_call_llm, compressor._llm_provider = True, "test-provider"
    sent = {}

    def call_llm(**kwargs):
        sent.update(kwargs)
        return _reply()

    monkeypatch.setattr("agent.auxiliary_client.call_llm", call_llm)

    _compressed, metrics = compressor.compress_trajectory(_over_budget_trajectory())

    assert metrics.was_compressed
    assert SECRET not in sent["messages"][0]["content"]
    assert "request succeeded" in sent["messages"][0]["content"]


def test_compress_trajectory_async_sends_no_key_to_the_summary_client(monkeypatch):
    compressor = _public_compressor(monkeypatch)
    compressor._use_call_llm = False
    create = AsyncMock(return_value=_reply())
    client = MagicMock()
    client.chat.completions.create = create
    compressor._get_async_client = MagicMock(return_value=client)

    _compressed, metrics = asyncio.run(compressor.compress_trajectory_async(_over_budget_trajectory()))

    assert metrics.was_compressed
    prompt = create.call_args.kwargs["messages"][0]["content"]
    assert SECRET not in prompt
    assert "request succeeded" in prompt


def test_compress_trajectory_async_sends_no_key_through_the_provider_router(monkeypatch):
    compressor = _public_compressor(monkeypatch)
    compressor._use_call_llm, compressor._llm_provider = True, "test-provider"
    sent = {}

    async def async_call_llm(**kwargs):
        sent.update(kwargs)
        return _reply()

    monkeypatch.setattr("agent.auxiliary_client.async_call_llm", async_call_llm)

    _compressed, metrics = asyncio.run(compressor.compress_trajectory_async(_over_budget_trajectory()))

    assert metrics.was_compressed
    assert SECRET not in sent["messages"][0]["content"]
    assert "request succeeded" in sent["messages"][0]["content"]
