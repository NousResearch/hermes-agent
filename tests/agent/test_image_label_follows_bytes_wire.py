"""Every wire builder declares an inline image as the type its bytes carry: Claude 400s a JPEG sent
as ``image/png`` on each request that replays it, whichever route (chat-completions, Responses,
Bedrock Converse) carries the history."""
import base64

from agent.bedrock_adapter import _convert_content_to_converse
from agent.codex_responses_adapter import _chat_content_to_responses_parts
from agent.transports import get_transport

JPEG = base64.b64encode(b"\xff\xd8\xff\xe0" + bytes(32)).decode()


def test_mislabelled_inline_image_is_sent_as_its_bytes_on_every_wire():
    wrong = f"data:image/png;base64,{JPEG}"
    content = [{"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": wrong}}]
    plain = [{"role": "user", "content": "hi"}, {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
    history = [*plain, {"role": "user", "content": content}]

    sent = get_transport("chat_completions").convert_messages(history, model="anthropic/claude-haiku-4.5")
    assert sent[-1]["content"][1]["image_url"]["url"] == f"data:image/jpeg;base64,{JPEG}"
    assert content[1]["image_url"]["url"] == wrong  # stored history is never mutated in place
    # A history with nothing to correct keeps its identity (no per-request copy).
    assert get_transport("chat_completions").convert_messages(plain, model="m") is plain

    responses = _chat_content_to_responses_parts(content)
    assert responses[1]["image_url"] == f"data:image/jpeg;base64,{JPEG}"

    converse = _convert_content_to_converse(content)
    assert converse[1]["image"]["format"] == "jpeg"
    # Converse's format enum has no ``jpg``: the common alias goes out as ``jpeg``.
    alias = [{"type": "image_url", "image_url": {"url": f"data:image/jpg;base64,{JPEG}"}}]
    assert _convert_content_to_converse(alias)[0]["image"]["format"] == "jpeg"
