"""Summarizer language rule (#130117): key on the user's messages, never on assistant drift."""
from types import SimpleNamespace
from unittest.mock import patch

from agent.context_compressor import SUMMARY_PREFIX, ContextCompressor


def _prompt(has_user_turn: bool) -> str:
    # The summary request is now system + user messages; the language rule lives in their text.
    with patch("agent.context_compressor.get_model_context_length", return_value=100000):
        compressor = ContextCompressor(model="test", quiet_mode=True)
    messages = compressor._build_summary_prompt("x", 500, None, "", has_user_turn)  # the rule is static template text
    return "\n".join(message["content"] for message in messages)


def test_user_turn_prompt_keys_language_on_user_messages_and_forbids_translation():
    prompt = _prompt(True)
    assert "language of the user's own messages (not assistant replies" in prompt
    assert "do not translate or switch to English" in prompt


def test_no_user_turn_prompt_grounds_language_in_source_turns_only():
    prompt = _prompt(False)
    assert "dominant natural language of the source turns being summarized" in prompt
    assert "language of the user's own messages" not in prompt


def test_summary_request_ends_with_the_users_own_words_after_an_english_summary():
    """#135470: an iterative update over an English previous summary, English narration and English
    tool output came back English. The request must END with the rule and the user's latest typed
    message: the model reads the opening rule first and the English material last."""
    with patch("agent.context_compressor.get_model_context_length", return_value=100000):
        cc = ContextCompressor(model="test", quiet_mode=True, protect_first_n=1, protect_last_n=2)
    messages = [{"role": "system", "content": "system prompt"},
                {"role": "user", "content": SUMMARY_PREFIX + "\n## Goal\nShip the image-share entry. " + "x" * 400},
                {"role": "assistant", "content": "Continuing from the summary."}]
    for i in range(6):
        messages.append({"role": "user", "content": f"请检查第{i}个分享模块的 EXIF 处理"})
        messages.append({"role": "assistant", "content": f"Checked module {i}: EXIF rotation is handled. " + "y" * 400})
    sent = []

    def fake_call_llm(**kwargs):
        sent.append(kwargs["messages"])
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="## Goal\n扩展分享功能。"), finish_reason="stop")])

    with patch("agent.context_compressor.call_llm", fake_call_llm):
        cc.compress(messages, current_tokens=90000, force=True)

    [request] = sent
    assert "PREVIOUS SUMMARY" in request[-1]["content"]
    body, anchor = request[-1]["content"].rsplit("The user's latest message, for its language only:\n", 1)
    asks = [m["content"] for m in messages if m["role"] == "user" and "EXIF" in m["content"]]
    summarized = "\n".join(str(m["content"]) for m in request[1:-1]) + body
    assert anchor == [ask for ask in asks if ask in summarized][-1]
    assert body.rstrip().endswith("do not translate or switch to English.")
