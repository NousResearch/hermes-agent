"""A chat that fits the model's window must reach the model: a compaction pass never swaps it for a larger one,
and overflow recovery that brought it under the window sends it instead of ending the turn ``compression_exhausted``,
which the gateway answers by resetting the chat."""

import json

import pytest

from tests.fakes.fake_llm_provider import Error, Text

WINDOW = 128_000


def _tokens(body):
    return len(json.dumps(body["messages"])) // 4


def _agent(fake_llm, **kwargs):
    from run_agent import AIAgent

    return AIAgent(model="test-model", provider="custom", base_url=fake_llm.base_url, api_key="fake-key", quiet_mode=True,
                   skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"], **kwargs)


def _history():  # ~50K tokens; no real usage on record unless a turn ran on it
    return [{"role": role, "content": "word " * 2000} for _ in range(10) for role in ("user", "assistant")]


PASTE = "PASTE-MARK " + "word " * 72_000  # ~90K tokens: over the window with the history, under it once compacted


def test_a_growing_pass_never_replaces_a_chat_that_has_no_store(fake_llm, monkeypatch):
    from agent.compaction.context_compressor import ContextCompressor

    fake_llm.reset(prompt_tokens_fn=_tokens)
    agent = _agent(fake_llm)
    chat = agent.run_conversation("start", conversation_history=_history())["messages"]
    real, passes = ContextCompressor.compress, []

    def grows_on_the_second_pass(self, messages, *args, **kwargs):
        passes.append(len(messages))
        out = real(self, messages, *args, **kwargs)
        return out if len(passes) == 1 else [*out, {"role": "assistant", "content": "ok"}, {"role": "user", "content": PASTE}]

    monkeypatch.setattr(ContextCompressor, "compress", grows_on_the_second_pass)
    result = agent.run_conversation(PASTE, conversation_history=chat)

    assert len(passes) >= 2
    assert not result.get("compression_exhausted"), result["final_response"]
    assert [json.dumps(b["messages"]).count("PASTE-MARK") for b in fake_llm.main_requests()] == [0, 1]


@pytest.mark.parametrize("paste, sent", [(PASTE, True), ("word " * 120_000, False)], ids=["fits-after-recovery", "never-fits"])
def test_overflow_recovery_sends_a_chat_that_fits_the_window(fake_llm, paste, sent):
    def model(record):
        size = _tokens(record["body"])
        return Text("answer") if size <= WINDOW else Error(
            400, f"This model's maximum context length is {WINDOW} tokens. However, your messages resulted in {size} tokens.")

    # No usage on record, so the estimate is not acted on and the provider is the first to say "too long".
    fake_llm.reset(script=model, prompt_tokens_fn=_tokens)
    result = _agent(fake_llm).run_conversation(paste, conversation_history=_history())

    assert bool(result.get("compression_exhausted")) is not sent
    assert (result["final_response"] == "answer") is sent
