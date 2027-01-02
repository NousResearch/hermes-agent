"""Token counts a provider reports somewhere other than the usual top-level ``usage`` are still counted, and an
empty report never hides or replaces real ones (MoonshotAI/kimi-code#5017, #4485)."""

from unittest.mock import MagicMock, patch

import pytest
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from agent.auxiliary_stream_watchdog import _ChatStreamAccumulator
from agent.codex_runtime import _consume_codex_event_stream
from agent.usage_pricing import hoist_choice_usage, normalize_usage

COUNTS = {"prompt_tokens": 1234, "completion_tokens": 56, "total_tokens": 1290,
          "prompt_tokens_details": {"cached_tokens": 1000}}


def _chunk(*, choice_usage=None, usage=None):
    choice = {"index": 0, "delta": {"content": "Hi"}, "finish_reason": None, "usage": choice_usage}
    return ChatCompletionChunk.construct(
        **ChatCompletionChunk.model_validate({"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                                              "choices": [choice]}).__dict__ | {"usage": usage})


@pytest.mark.parametrize("outer", [None, {}, {"prompt_tokens": 7, "completion_tokens": 1, "total_tokens": 8}])
def test_choice_usage_counts_unless_the_outer_report_has_its_own(outer):
    response = hoist_choice_usage(ChatCompletion.construct(**ChatCompletion.model_validate({
        "id": "c", "object": "chat.completion", "created": 0, "model": "m", "choices": [{
            "index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hi"}, "usage": COUNTS}],
    }).__dict__ | {"usage": outer}))
    counted = normalize_usage(response.usage)
    if not outer:
        assert response.model_dump()["usage"]["prompt_tokens"] == 1234  # still an SDK object
    assert (counted.prompt_tokens, counted.cache_read_tokens) == ((7, 0) if outer else (1234, 1000))


def test_a_later_empty_report_keeps_the_last_real_counts():
    acc = _ChatStreamAccumulator()
    for chunk in (_chunk(choice_usage=COUNTS), _chunk(choice_usage={}), _chunk(usage={})):
        acc.feed(chunk)
    assert normalize_usage(acc.usage).prompt_tokens == 1234


@pytest.mark.parametrize("nested", [None, {}, {"input_tokens": 7, "output_tokens": 1}])
def test_responses_usage_beside_the_response_is_the_second_choice(nested):
    events = [
        {"type": "response.output_text.delta", "delta": "Hi"},
        {"type": "response.completed", "usage": {"input_tokens": 1234, "output_tokens": 56},
         "response": {"id": "r", "status": "completed", "usage": nested}},
    ]
    final = _consume_codex_event_stream(iter(events), model="m")
    assert normalize_usage(final.usage).prompt_tokens == (7 if nested else 1234)


@pytest.mark.parametrize("trailer, reason", [(None, "length"), ({"prompt_tokens": 9, "completion_tokens": 1}, "stop")])
def test_running_choice_usage_does_not_make_a_cut_off_reply_look_finished(trailer, reason):
    """No finish_reason: only a usage trailer proves the stream ended; the counts are kept either way."""
    from run_agent import AIAgent

    chunks = [_chunk(choice_usage=COUNTS)]
    if trailer:
        chunks.append(ChatCompletionChunk.construct(id="c", choices=[], model="m", usage=CompletionUsage.construct(**trailer)))
    agent = AIAgent(api_key="k", base_url="https://example.com/v1", model="m", quiet_mode=True,
                    skip_context_files=True, skip_memory=True)
    client = MagicMock()
    client.chat.completions.create.side_effect = lambda *a, **kw: iter(chunks)
    with patch.object(AIAgent, "_create_request_openai_client", return_value=client), \
            patch.object(AIAgent, "_close_request_openai_client"):
        response = agent._interruptible_streaming_api_call({})
    assert response.choices[0].finish_reason == reason
    assert normalize_usage(response.usage).prompt_tokens == (9 if trailer else 1234)
