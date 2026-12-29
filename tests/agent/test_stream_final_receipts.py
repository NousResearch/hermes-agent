"""Chat streaming: a final usage receipt (metered ``choices=[]`` trailer or a metered choice with a
finish reason) is booked once before an interrupt or a read-failure resend. Interim snapshots,
null-like finish spellings, counts-less or malformed usage and error frames are never held."""
import httpx
import pytest
from openai._models import construct_type
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk

from tests.agent import test_run_agent as _base
from tests.agent.test_run_agent_providers_streaming import _make_chunk

agent = _base.agent
_mock_plugin_discovery = _base._mock_plugin_discovery

FULL = dict(prompt_tokens=11, completion_tokens=2, total_tokens=13)


def _frame(finish=None, usage=None, trailer=False, **extra):
    choices = [] if trailer else [dict(index=0, delta=dict(role="assistant", content=None), finish_reason=finish)]
    return construct_type(type_=ChatCompletionChunk, value=dict(
        id="c", created=1, object="chat.completion.chunk", model="test/model", choices=choices, usage=usage, **extra))


@pytest.mark.parametrize("frames,expect_posts,expect", [
    (["INT", _frame(usage=FULL, trailer=True)], [[0, 0, 0]], [1, 11, 2]),
    (["INT", _frame("stop", FULL)], [[0, 0, 0]], [1, 11, 2]),
    (["INT", _frame("END", FULL)], [[0, 0, 0]], [1, 11, 2]),  # production alias folding
    (["INT", _frame(None, FULL)], [[0, 0, 0]], [0, 0, 0]),  # interim snapshot
    (["INT", _frame(" None ", FULL)], [[0, 0, 0]], [0, 0, 0]),  # null-like spelling
    (["INT", _frame(usage={}, trailer=True)], [[0, 0, 0]], [0, 0, 0]),
    ([_frame("stop", FULL), "READ"], [[0, 0, 0], [1, 11, 2]], [2, 11, 2]),  # booked BEFORE the resend
    ([_frame("stop", dict(input_tokens=11, output_tokens=2)), "READ"], [[0, 0, 0], [1, 11, 2]], [2, 11, 2]),
    ([_frame("null", FULL), "READ"], [[0, 0, 0], [0, 0, 0]], [1, 0, 0]),
    ([_frame("  ", FULL), "READ"], [[0, 0, 0], [0, 0, 0]], [1, 0, 0]),
    ([_frame(None, FULL), "READ"], [[0, 0, 0], [0, 0, 0]], [1, 0, 0]),
    ([_frame("stop", FULL, error_type="bad"), "READ"], [[0, 0, 0], [0, 0, 0]], [1, 0, 0]),
    ([_frame("stop", {}), _frame(None, FULL), "READ"], [[0, 0, 0], [0, 0, 0]], [1, 0, 0]),  # no real receipt first
    ([_frame("stop", FULL), _frame(usage=dict(prompt_tokens=11, completion_tokens=-1), trailer=True), "READ"],
     [[0, 0, 0], [1, 11, 2]], [2, 11, 2]),  # a malformed later report never replaces the valid one
    ([_frame("stop", FULL), _frame(usage=dict(prompt_tokens=11), trailer=True), "READ"],
     [[0, 0, 0], [1, 11, 0]], [2, 11, 0]),  # a valid later report supersedes
    ([_frame("stop", dict(prompt_tokens=0, completion_tokens=0)), "READ"], [[0, 0, 0], [1, 0, 0]], [2, 0, 0]),
    ([_frame({"odd": 1}), _frame({"odd": 1}, FULL), "READ"], [[0, 0, 0], [1, 11, 2]], [2, 11, 2]),  # malformed reason
], ids=["int_trailer", "int_stop", "int_alias_reason", "int_interim", "int_null_like", "int_empty_usage",
        "read_stop", "read_alias_counts", "read_null", "read_blank", "read_interim", "read_error_frame",
        "read_empty_then_interim", "read_malformed_after_final", "read_single_after_final", "read_zero_counts",
        "read_object_reason"])
def test_final_receipt_booked_before_early_exit(agent, monkeypatch, frames, expect_posts, expect):
    import agent.turn_usage as tu
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "1")
    agent.platform = "cli"
    posts = []

    def stats():
        return [agent.session_api_calls, agent.session_prompt_tokens, agent.session_completion_tokens]

    def gen():
        for f in frames:
            if f == "INT":
                agent._interrupt_requested = True
            elif f == "READ":
                raise httpx.ReadError("err")
            else:
                yield f

    def create(**kw):
        posts.append(stats())
        return gen() if len(posts) == 1 else iter([_make_chunk(content="retry", finish_reason="stop")])
    agent.client.chat.completions.create.side_effect = create
    try:
        r = agent._interruptible_streaming_api_call({"model": agent.model, "messages": []})
        tu.record_response_usage(agent, r, messages=[], api_call_count=1, api_duration=0.1,
                                 compression_attempts=0, max_compression_attempts=0)
    except InterruptedError:
        pass
    assert posts == expect_posts
    assert stats() == expect
