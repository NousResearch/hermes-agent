"""The compaction summary request is sized to the summary model's window, and one refused as too long is resent smaller."""

import json

import pytest

from agent.auxiliary_error_policy import stream_negotiation_reraises
from agent.context_compressor import ContextCompressor
from agent.error_classifier import classify_api_error
from agent.model_metadata import estimate_messages_tokens_rough

_ZH = "这是一个很长的中文对话内容用来测试压缩"


class _TooLong(Exception):
    status_code = 400


def _compressor(accepts, **attrs):
    """A 128K compressor whose summary model answers only requests ``accepts`` says yes to; and its request sizes."""
    c = ContextCompressor(model="main", config_context_length=128_000, quiet_mode=True)
    for name, value in attrs.items():
        setattr(c, name, value)
    sent = []

    def call(messages, *_args, **_kwargs):
        sent.append(estimate_messages_tokens_rough(messages))
        if not accepts(sent[-1]):
            raise _TooLong("Your input exceeds the context window of this model.")
        return "## Goal\nkept"

    c._call_summary_llm = call
    return c, sent


def _turns(unit):
    return [{"role": role, "content": f"{i} " + (unit * 200)[:700]} for i in range(200) for role in ("user", "assistant")]


@pytest.mark.parametrize("attrs,smallest,largest", [
    ({}, 90_000, 128_000),  # the main model summarizes
    ({"summary_model": "aux", "_aux_context_window": 80_000}, 50_000, 80_000),
    ({"summary_model": "aux", "_aux_context_window": 1_000_000}, 150_000, 1_000_000),  # room for all of it: not cut
])
def test_chinese_request_fits_the_summary_models_window(attrs, smallest, largest):
    c, sent = _compressor(lambda size: size <= largest, **attrs)
    assert "kept" in c._generate_summary(_turns(_ZH))
    assert len(sent) == 1 and smallest < sent[0] <= largest


def test_tool_call_arguments_count_when_the_request_is_cut_to_fit():
    c, sent = _compressor(lambda size: True, context_length=64_000)
    c._generate_summary([row for i in range(120) for row in (
        {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {
            "name": "write_file", "arguments": json.dumps({"path": f"{i}.md", "content": (_ZH * 200)[:800]}, ensure_ascii=False)}}]},
        {"role": "tool", "tool_call_id": f"c{i}", "content": "ok"})])
    assert 40_000 < sent[0] <= 64_000


def test_request_refused_as_too_long_is_resent_once_smaller():
    c, sent = _compressor(lambda size: size <= 30_000)
    assert "kept" in c._generate_summary(_turns("some long english conversation text here "))
    assert len(sent) == 2 and sent[1] <= 30_000 < sent[0]
    # A long previous summary counts too: each part was under the smaller cap, so the same request went out again.
    c, sent = _compressor(lambda size: size <= 85_000, _previous_summary="## Goal\n" + (_ZH * 3000)[:50_000])
    assert "kept" in c._generate_summary(_turns(_ZH)[:73])
    assert len(sent) == 2 and sent[1] <= 85_000 < sent[0]
    c, sent = _compressor(lambda size: False)
    assert c._generate_summary(_turns(_ZH)) is None
    assert len(sent) == 2  # one smaller retry, then the usual failure path
    assert stream_negotiation_reraises(classify_api_error(_TooLong("Your input exceeds the context window of this model.")))
