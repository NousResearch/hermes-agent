"""A real output cut can resume inside the same assistant message on chat servers."""

from types import SimpleNamespace

import pytest

from agent.error_classifier import ClassifiedError, FailoverReason
from agent.turn_truncation import retry_without_prefill, supports_open_length_continuation
from hermes_constants import PARTIAL_STREAM_STUB_ID
from tests.agent import test_continuation_ceiling_wedge as ceiling
from tests.agent.test_run_agent import _mock_response

loop_agent = ceiling.loop_agent


@pytest.fixture
def local(loop_agent):
    loop_agent.provider = "custom"
    loop_agent.base_url = "http://127.0.0.1:8000/v1"
    loop_agent.max_tokens = 1024
    loop_agent.context_compressor.context_length = 32768
    return loop_agent


def _assert_request(call, prefix=None):
    rows = call.kwargs["messages"]
    assert not any(key.startswith("_") for row in rows for key in row)
    extra = call.kwargs.get("extra_body") or {}
    if prefix is None:
        assert "continue_final_message" not in extra
        assert "add_generation_prompt" not in extra
        assert rows[-1]["role"] == "user"
    else:
        assert extra.get("continue_final_message") is True
        assert extra.get("add_generation_prompt") is False
        assert [m["role"] for m in rows] == ["system", "user", "assistant"]
        assert rows[-1]["content"] == prefix


@pytest.mark.parametrize("end", ["stop", "ceiling", "window"])
def test_open_turn(local, end):
    pieces = ["def foo(x):\n    ", "if x > 0:\n        ", "return x\n    ", "return 0"]
    create = local.client.chat.completions.create
    replies = [_mock_response(text, "length") for text in pieces]
    if end == "window":
        replies = replies[:2]
        replies[-1].usage = SimpleNamespace(prompt_tokens=32638, completion_tokens=40, total_tokens=32678)
    elif end == "stop":
        replies[-1] = _mock_response(pieces[-1])
    create.side_effect = replies
    result = ceiling._run(local, "Write foo.")

    assert create.call_count == len(replies)
    _assert_request(create.call_args_list[0])
    for i, call in enumerate(create.call_args_list[1:], 1):
        _assert_request(call, "".join(pieces[:i]))
    expected = "".join(pieces[:len(replies)]).strip()
    assert result["completed"] == (end == "stop")
    assert result.get("partial", False) == (end != "stop")
    assert result.get("answer_text", result["final_response"]) == expected
    rows = result["messages"]
    assert [m["role"] for m in rows] == ["user", "assistant"]
    assert rows[-1]["content"] == expected
    assert not any(k.startswith("_length_continuation") for m in rows for k in m)


@pytest.mark.parametrize("text,attrs", [
    ("", {}), ("first ", {"id": PARTIAL_STREAM_STUB_ID}),
    ("first ", {"_dropped_tool_names": ["write_file"]}), ("first ", {"_stop_read_as_length": True}),
])
def test_closed_turn(local, text, attrs):
    cut = _mock_response(text, "length")
    vars(cut).update(attrs)
    create = local.client.chat.completions.create
    create.side_effect = [cut, _mock_response("done")]
    assert ceiling._run(local, "Answer.")["completed"]
    _assert_request(create.call_args_list[1])


def test_hosted_nudge(loop_agent):
    create = loop_agent.client.chat.completions.create
    create.side_effect = [_mock_response("first ", "length"), _mock_response("done")]
    assert ceiling._run(loop_agent, "Answer.")["completed"]
    _assert_request(create.call_args_list[1])


@pytest.mark.parametrize("mode", ["codex_responses", "anthropic_messages", "bedrock_converse"])
def test_only_chat_completions(mode):
    assert not supports_open_length_continuation(SimpleNamespace(api_mode=mode))


@pytest.mark.parametrize("provider,url,allowed", [
    ("custom", "http://127.0.0.1:8000/v1", True), ("custom", "https://gpu.example.org/v1", False),
    ("custom", "https://api.together.xyz/v1", False), ("custom", "https://api.mistral.ai/v1", False),
    ("custom", "https://api.openai.com/v1", False), ("custom", "https://openrouter.ai/v1", False),
    ("openai", "https://api.openai.com/v1", False),
    ("vllm", "https://gpu.example.org/v1", True), ("sglang", "https://gpu.example.org/v1", True),
    ("llama.cpp", "https://gpu.example.org/v1", True), ("lmstudio", "https://gpu.example.org/v1", True),
])
def test_provider(provider, url, allowed):
    route = SimpleNamespace(api_mode="chat_completions", provider=provider, base_url=url)
    assert supports_open_length_continuation(route) is allowed


@pytest.mark.parametrize("status", [400, 422])
def test_rejection_retries_once_per_route(local, status):
    error = RuntimeError("continue_final_message not permitted")
    error.status_code = status
    create = local.client.chat.completions.create
    create.side_effect = [_mock_response("a ", "length"), error, _mock_response("b"),
                          _mock_response("c ", "length"), _mock_response("d")]
    result = ceiling._run(local, "First.")
    assert result["final_response"] == "a b"
    assert ceiling._run(local, "Next.", result["messages"])["final_response"] == "c d"
    _, rejected, retry, _, later = create.call_args_list
    _assert_request(rejected, "a ")
    _assert_request(retry)
    _assert_request(later)
    assert retry.kwargs["max_tokens"] == rejected.kwargs["max_tokens"] > local.max_tokens
    local.base_url = "http://localhost:8080/v1"
    assert supports_open_length_continuation(local)


def test_context_pressure_keeps_normal_recovery(local):
    messages = [{"role": "assistant", "_length_continuation_fragment": "open"}]
    error = ClassifiedError(FailoverReason.context_overflow, status_code=400)
    assert not retry_without_prefill(local, error, messages, {"extra_body": {"continue_final_message": True}})
    assert supports_open_length_continuation(local)
