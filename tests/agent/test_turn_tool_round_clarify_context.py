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


def test_stage_tool_call_message_masks_secrets_in_context_and_preserves_cleaned_preamble():
    """Secrets in context are masked and a cleaned preamble is never overwritten with raw text."""
    from agent.chat_completion_helpers import _assistant_content_for_storage

    fake_key = "sk-proj-abcdefghijklmnopqrstuvwxyz1234567890"
    delivered: list[str] = []

    class _CleaningStubAgent(_StubAgent):
        def _strip_think_blocks(self, text: str) -> str:
            import re
            return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

        def _build_assistant_message(self, assistant_message, finish_reason):
            msg = super()._build_assistant_message(assistant_message, finish_reason)
            msg["content"] = _assistant_content_for_storage(self, assistant_message)
            return msg

    agent = _CleaningStubAgent(
        interim_cb=lambda text, *, already_streamed=False: delivered.append(text),
    )
    msg = _clarify_msg(
        content=f"<think>private</think>Preamble key {fake_key}",
        context=f"Found key {fake_key} in config; rotate it?",
    )
    staged, _ = stage_tool_call_message(agent, assistant_message=msg, finish_reason="tool_calls", messages=[])
    assert fake_key not in staged["content"]
    assert "<think>" not in staged["content"]
    assert "rotate it?" in staged["content"]

    agent._emit_interim_assistant_message(staged)
    assert len(delivered) == 1
    assert fake_key not in delivered[0]

    # Identical secret-bearing prose and context deduplicate after masking.
    dup_msg = _clarify_msg(
        content=f"Found key {fake_key} in config; rotate it?",
        context=f"Found key {fake_key} in config; rotate it?",
    )
    staged_dup, _ = stage_tool_call_message(agent, assistant_message=dup_msg, finish_reason="tool_calls", messages=[])
    assert staged_dup["content"].count("rotate it?") == 1
    assert fake_key not in staged_dup["content"]


def test_codex_commentary_turn_still_delivers_clarify_context():
    """Codex commentary items must not hide clarify `context` when interims are enabled."""
    delivered: list[str] = []
    agent = _StubAgent(interim_cb=lambda text, *, already_streamed=False: delivered.append(text))
    msg = _clarify_msg(content="", context="Decision background for Codex.")
    staged, _ = stage_tool_call_message(agent, assistant_message=msg, finish_reason="tool_calls", messages=[])
    staged["codex_message_items"] = [
        {"type": "message", "phase": "commentary", "content": [{"type": "output_text", "text": "Checking"}]}
    ]

    agent._emit_interim_assistant_message(staged)
    assert len(delivered) == 1
    assert "Checking" in delivered[0]
    assert "Decision background for Codex." in delivered[0]


def test_streamed_preamble_appended_with_clarify_context_streams_only_suffix():
    """Append-only surfaces get only the new context suffix, not a repeated preamble."""
    deltas: list[str] = []
    interims: list[tuple[str, bool]] = []
    agent = _StubAgent(interim_cb=lambda text, *, already_streamed=False: interims.append((text, already_streamed)))
    agent.stream_delta_callback = lambda text: deltas.append(text)
    agent._streamed_visible_text = "Checking config."
    agent._interim_content_fully_streamed = lambda content: content.strip() == agent._streamed_visible_text.strip()

    msg = _clarify_msg(content="Checking config.", context="Found 2 mismatches.")
    staged, _ = stage_tool_call_message(agent, assistant_message=msg, finish_reason="tool_calls", messages=[])
    agent._emit_interim_assistant_message(staged)

    assert deltas == ["\n\nFound 2 mismatches."]
    assert interims == [("Checking config.\n\nFound 2 mismatches.", True)]


def test_malformed_clarify_empty_questions_does_not_promote_context():
    """A clarify call with empty questions must not stage or emit context."""
    tc = SimpleNamespace(
        id="call_bad",
        function=SimpleNamespace(name="clarify", arguments=json.dumps({"context": "orphan", "questions": []})),
    )
    msg = SimpleNamespace(content="", tool_calls=[tc], anthropic_content_blocks=None)
    agent = _StubAgent()
    staged, _ = stage_tool_call_message(agent, assistant_message=msg, finish_reason="tool_calls", messages=[])
    assert staged["content"] == ""
