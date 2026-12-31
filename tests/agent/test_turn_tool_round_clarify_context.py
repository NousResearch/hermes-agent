"""Regression tests for publishing optional `clarify` `context` before the card (#168346)."""

from __future__ import annotations

import json
from types import SimpleNamespace

from agent.stream_delivery import StreamDeliveryMixin
from agent.turn_tool_round import stage_tool_call_message


class _StubAgent(StreamDeliveryMixin):
    def __init__(self, *, interim_cb=None, clarify_context_cb=None):
        self.interim_assistant_callback = interim_cb
        self.clarify_context_callback = clarify_context_cb
        self._delivered_interim_texts = set()
        self._last_content_with_tools = None
        self._last_content_tools_all_housekeeping = False
        self._mute_post_response = False
        self._post_tool_empty_retried = False
        self._dropped_toolcall_retries = 0
        self._thinking_prefill_retries = 0
        self._empty_content_retries = 0
        self._hold_stream = False
        self._hold_silence_reply = False
        self._streamed_visible_text = ""

    def _build_assistant_message(self, assistant_message, finish_reason):
        msg = {
            "role": "assistant",
            "content": assistant_message.content,
            "finish_reason": finish_reason,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in assistant_message.tool_calls
            ],
        }
        blocks = getattr(assistant_message, "anthropic_content_blocks", None)
        if blocks is not None:
            msg["anthropic_content_blocks"] = list(blocks)
        return msg

    def _strip_think_blocks(self, text: str) -> str:
        return text

    def _has_content_after_think_block(self, text: str) -> bool:
        return bool(text and text.strip())

    def _has_stream_consumers(self) -> bool:
        return bool(self.interim_assistant_callback or self.clarify_context_callback)

    def _should_emit_quiet_tool_messages(self) -> bool:
        return False

    def _interim_content_fully_streamed(self, content: str) -> bool:
        return False

    def _enqueue_stream_hook(self, *args, **kwargs) -> None:
        pass


def _clarify_msg(content: str | None, context: str | None = None, *, anthropic_blocks=None):
    payload = {"questions": [{"question": "Proceed?", "choices": ["Yes", "No"]}]}
    if context is not None:
        payload["context"] = context
    tc = SimpleNamespace(
        id="call_clarify_1",
        function=SimpleNamespace(name="clarify", arguments=json.dumps(payload)),
    )
    return SimpleNamespace(
        content=content,
        tool_calls=[tc],
        anthropic_content_blocks=anthropic_blocks,
    )


def test_stage_tool_call_message_promotes_clarify_context_on_empty_content():
    """Thinking-only turn calling clarify with `context` persists and emits it once."""
    delivered: list[tuple[str, bool]] = []
    agent = _StubAgent(interim_cb=lambda text, *, already_streamed=False: delivered.append((text, already_streamed)))
    blocks = [{"type": "thinking", "thinking": "internal"}, {"type": "tool_use", "id": "call_clarify_1"}]
    msg = _clarify_msg(
        content="",
        context="Checked `/etc/hosts`: 1725 bytes, root-owned.",
        anthropic_blocks=blocks,
    )

    staged, dup = stage_tool_call_message(agent, assistant_message=msg, finish_reason="tool_calls", messages=[])
    assert dup is False
    assert staged["content"] == "Checked `/etc/hosts`: 1725 bytes, root-owned."
    assert staged["anthropic_content_blocks"] == blocks

    agent._emit_interim_assistant_message(staged)
    assert delivered == [("Checked `/etc/hosts`: 1725 bytes, root-owned.", False)]


def test_stage_tool_call_message_delivers_clarify_context_when_interim_off():
    """With interim messages off, `clarify_context_callback` still receives the context."""
    delivered: list[str] = []
    agent = _StubAgent(
        interim_cb=None,
        clarify_context_cb=lambda text, *, already_streamed=False: delivered.append(text),
    )
    msg = _clarify_msg(content="", context="Deployment diff affects 3 services.")

    staged, _ = stage_tool_call_message(agent, assistant_message=msg, finish_reason="tool_calls", messages=[])
    agent._emit_interim_assistant_message(staged)
    assert delivered == ["Deployment diff affects 3 services."]


def test_stage_tool_call_message_appends_without_duplicating_existing_prose():
    """Short preamble + distinct context combines cleanly; identical context is not doubled."""
    agent = _StubAgent()
    msg = _clarify_msg(content="Summary:", context="Option A is faster; Option B is safer.")
    staged, _ = stage_tool_call_message(agent, assistant_message=msg, finish_reason="tool_calls", messages=[])
    assert staged["content"] == "Summary:\n\nOption A is faster; Option B is safer."

    same_msg = _clarify_msg(
        content="Option A is faster; Option B is safer.",
        context="Option A is faster; Option B is safer.",
    )
    staged_same, _ = stage_tool_call_message(
        agent, assistant_message=same_msg, finish_reason="tool_calls", messages=[]
    )
    assert staged_same["content"] == "Option A is faster; Option B is safer."
