"""#135470: the rolling micro-compaction summary carries the batch summarizer's language rule.

An exchange holds only assistant and tool rows, so the rule alone would name a language the micro
summarizer never sees: the user's latest message rides along as the reference.
"""

from types import SimpleNamespace
from unittest.mock import patch

from agent.context_compressor import _SECTION_INSTRUCTIONS, ContextCompressor


def test_micro_summary_prompt_keeps_the_users_language():
    """The reference is the user's LATEST message: a switch to Chinese counts even while the
    absorbed exchange still answers an English one."""
    cc = ContextCompressor(model="test-model", threshold_percent=0.75, protect_first_n=1, protect_last_n=2,
                           quiet_mode=True, config_context_length=40960, provider="test")
    cc._micro_compact_enabled = True
    messages = [{"role": "system", "content": "system prompt"}]
    for i in range(6):
        ask = f"please fix parser bug {i}" if i < 3 else f"请帮我修复第{i}个解析错误"
        messages.append({"role": "user", "content": ask})
        messages.append({"role": "assistant", "content": f"Fixed parser bug {i}. " + "z" * 400})
    sent = []

    def fake_call_llm(**kwargs):
        sent.append(kwargs["messages"])
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="已修复解析错误。"), finish_reason="stop")])

    with patch("agent.auxiliary_client.call_llm", fake_call_llm):
        cc._micro_compact(list(messages))

    [request] = sent
    prompt = "\n".join(m["content"] for m in request)
    assert _SECTION_INSTRUCTIONS[True]["language"].strip() in prompt
    assert "请帮我修复第5个解析错误" in prompt
