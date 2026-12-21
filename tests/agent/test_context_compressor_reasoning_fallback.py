"""Reasoning-model summaries must not trip the empty-content failure path.

Local / thinking backends (DeepSeek, Qwen, Kimi) often return content=""
with the usable text in reasoning / reasoning_content. _generate_summary
should accept that via extract_content_or_reasoning, bound the fallback
so a CoT dump cannot grow the transcript, and still fail closed when
both fields are empty (#11978).
"""

from agent.auxiliary_client import extract_content_or_reasoning
from agent.context_compressor import SUMMARY_PREFIX, ContextCompressor
from tests.fakes.fake_llm_provider import MODEL_ID, Text


def _compressor(fake_llm, **overrides):
    kwargs = dict(
        model=MODEL_ID,
        config_context_length=100_000,
        provider="custom",
        base_url=fake_llm.base_url,
        api_key="sk-fake-test",
        quiet_mode=True,
        tail_mode="legacy",
    )
    kwargs.update(overrides)
    return ContextCompressor(**kwargs)


def _turns():
    return [
        {"role": "user", "content": "do something"},
        {"role": "assistant", "content": "ok"},
    ]


def test_empty_content_uses_reasoning_content(fake_llm):
    fake_llm.push_aux(Text("", reasoning="kept reasoning summary"))
    out = _compressor(fake_llm)._generate_summary(_turns())
    assert out is not None
    assert "kept reasoning summary" in out
    assert out.startswith(SUMMARY_PREFIX)


def test_whitespace_content_falls_back_for_dict_and_object(fake_llm):
    fake_llm.push_aux(Text(" ", reasoning="wire reasoning"))
    out = _compressor(fake_llm)._generate_summary(_turns())
    assert out is not None
    assert "wire reasoning" in out

    # Also verify dict-shaped and custom-object message payloads directly.
    class _Msg:
        content = " "
        reasoning_content = "object reasoning"

    for message, needle in (
        ({"content": " ", "reasoning_content": "dict reasoning"}, "dict reasoning"),
        (_Msg(), "object reasoning"),
    ):
        assert extract_content_or_reasoning({"choices": [{"message": message}]}) == needle


def test_oversized_reasoning_fallback_is_truncated(fake_llm):
    reasoning = "t" * 20_000
    fake_llm.push_aux(Text("", reasoning=reasoning))
    out = _compressor(fake_llm)._generate_summary(_turns())
    assert out is not None
    assert reasoning not in out
    assert len(out) < 15_000


def test_empty_content_without_reasoning_still_fails(fake_llm):
    fake_llm.set_aux_responder(lambda _req: Text(None))
    out = _compressor(fake_llm)._generate_summary(_turns())
    assert out is None
