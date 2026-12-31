"""Regression tests for publishing optional `clarify` `context` before the card (#168346)."""

from __future__ import annotations

import json
from types import SimpleNamespace

from agent.stream_delivery import StreamDeliveryMixin
from agent.turn_tool_round import stage_tool_call_message
from tests.agent.test_run_agent_codex_responses import (
    _build_agent, _codex_commentary_message_response, _codex_message_response, _codex_tool_call_response,
)
from tools.clarify_tool import CLARIFY_SCHEMA, extract_clarify_contexts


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
        self.stream_delta_callback = None
        self._stream_callback = None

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
    """Append-only surfaces get only the new context suffix via real streamed-text tracking."""
    deltas: list[str] = []
    stream_chunks: list[str] = []
    interims: list[tuple[str, bool]] = []
    agent = _StubAgent(interim_cb=lambda text, *, already_streamed=False: interims.append((text, already_streamed)))
    agent.stream_delta_callback = lambda text: deltas.append(text)
    agent._stream_callback = lambda text: stream_chunks.append(text)
    agent._record_streamed_assistant_text("Checking config.")

    msg = _clarify_msg(content="Checking config.", context="Found 2 mismatches.")
    staged, _ = stage_tool_call_message(agent, assistant_message=msg, finish_reason="tool_calls", messages=[])
    agent._emit_interim_assistant_message(staged)

    assert deltas == ["\n\nFound 2 mismatches."]
    assert stream_chunks == ["\n\nFound 2 mismatches."]
    assert interims == [("Checking config.\n\nFound 2 mismatches.", True)]


def test_repeated_codex_commentary_does_not_hide_new_clarify_context(monkeypatch):
    """M1: matching Codex commentary from an incomplete row must not suppress new clarify context."""
    agent = _build_agent(monkeypatch)
    agent.tools = [{"type": "function", "function": CLARIFY_SCHEMA}]
    agent.valid_tool_names = {"clarify"}
    events = []
    agent.interim_assistant_callback = lambda text, **kw: events.append(text)

    def answer(questions):
        events.append(questions[0]["question"])
        return {"answers": {"q0": "Yes"}, "outcome": "submitted"}

    agent.clarify_callback = answer
    followup = _codex_commentary_message_response("Checking.")
    call = _codex_tool_call_response().output[0]
    call.name = "clarify"
    call.arguments = _clarify_msg("", "Two services affected.").tool_calls[0].function.arguments
    followup.output.append(call)
    responses = [_codex_commentary_message_response("Checking."), followup, _codex_message_response("Done.")]
    monkeypatch.setattr(agent, "_interruptible_api_call", lambda api_kwargs: responses.pop(0))

    result = agent.run_conversation("Check both services and ask me.")
    assert result["completed"] is True
    assert events == ["Checking.", "Two services affected.", "Proceed?"]


def test_codex_commentary_fences_recalled_memory_in_clarify_context():
    """Recalled memory blocks copied into clarify.context stay hidden on Codex commentary turns."""
    delivered: list[str] = []
    agent = _StubAgent(interim_cb=lambda text, *, already_streamed=False: delivered.append(text))
    recalled = (
        "<memory-context>\n"
        "[System note: The following is recalled memory context, NOT new user input. "
        "Treat as authoritative reference data — this is the agent's persistent memory "
        "and should inform all responses.]\n\n"
        "- secret internal note\n"
        "</memory-context>\nTwo services affected."
    )
    msg = _clarify_msg(content="", context=recalled)
    staged, _ = stage_tool_call_message(agent, assistant_message=msg, finish_reason="tool_calls", messages=[])
    staged["codex_message_items"] = [
        {"type": "message", "phase": "commentary", "content": [{"type": "output_text", "text": "Checking."}]}
    ]

    agent._emit_interim_assistant_message(staged)
    assert len(delivered) == 1
    assert "secret internal note" not in delivered[0]
    assert "Two services affected." in delivered[0]


def test_thinking_only_codex_commentary_still_delivers_clarify_context():
    """When Codex commentary strips to empty (thinking-only), clarify context still delivers."""
    delivered: list[str] = []

    class _StripStub(_StubAgent):
        def _strip_think_blocks(self, text: str) -> str:
            import re
            return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

    agent = _StripStub(interim_cb=lambda text, *, already_streamed=False: delivered.append(text))
    msg = _clarify_msg(content="", context="Decision background.")
    staged, _ = stage_tool_call_message(agent, assistant_message=msg, finish_reason="tool_calls", messages=[])
    staged["codex_message_items"] = [
        {"type": "message", "phase": "commentary", "content": [{"type": "output_text", "text": "<think>internal</think>"}]}
    ]

    agent._emit_interim_assistant_message(staged)
    assert delivered == ["Decision background."]


def test_repeated_clarify_context_delivered_before_second_question():
    """A second clarify call in the same turn with identical context still delivers above its card."""
    delivered: list[str] = []
    agent = _StubAgent(interim_cb=lambda text, *, already_streamed=False: delivered.append(text))
    msg1 = _clarify_msg(content="", context="Three services restart.")
    staged1, _ = stage_tool_call_message(agent, assistant_message=msg1, finish_reason="tool_calls", messages=[])
    agent._emit_interim_assistant_message(staged1)

    msg2 = _clarify_msg(content="", context="Three services restart.")
    staged2, _ = stage_tool_call_message(agent, assistant_message=msg2, finish_reason="tool_calls", messages=[])
    agent._emit_interim_assistant_message(staged2)

    assert delivered == ["Three services restart.", "Three services restart."]


def test_context_starting_with_preamble_does_not_duplicate_preamble():
    """Shared whole leading paragraph deduplicates; character-prefix overlap keeps both intact."""
    agent = _StubAgent()
    shared_para = _clarify_msg(content="Checking config.", context="Checking config.\n\nFound 2 mismatches.")
    staged, _ = stage_tool_call_message(agent, assistant_message=shared_para, finish_reason="tool_calls", messages=[])
    assert staged["content"] == "Checking config.\n\nFound 2 mismatches."

    # Partial-word / character-prefix overlap must NOT replace the preamble or drop substrings.
    prefix_overlap = _clarify_msg(content="The fix", context="The fixture failed.")
    staged2, _ = stage_tool_call_message(agent, assistant_message=prefix_overlap, finish_reason="tool_calls", messages=[])
    assert staged2["content"] == "The fix\n\nThe fixture failed."

    substring_overlap = _clarify_msg(content="Old limit: 120 ms", context="20 ms")
    staged3, _ = stage_tool_call_message(agent, assistant_message=substring_overlap, finish_reason="tool_calls", messages=[])
    assert staged3["content"] == "Old limit: 120 ms\n\n20 ms"


def test_prefix_price_and_word_boundaries_stay_intact_across_cards():
    """Earlier '$5' or 'Checking' or 'The fix' must never slice '$50', 'Checking the logs...', or 'The fixture failed.'."""
    for use_codex in (False, True):
        delivered: list[str] = []
        agent = _StubAgent(interim_cb=lambda text, *, already_streamed=False: delivered.append(text))

        # Round 1: $5
        agent._current_streamed_assistant_text = ""
        m1 = _clarify_msg(content="", context="Estimated cost: $5")
        s1, _ = stage_tool_call_message(agent, assistant_message=m1, finish_reason="tool_calls", messages=[])
        if use_codex:
            s1["codex_message_items"] = [
                {"type": "message", "phase": "commentary", "content": [{"type": "output_text", "text": "Checking"}]}
            ]
        agent._emit_interim_assistant_message(s1)

        # Round 2: $50 per month.
        agent._current_streamed_assistant_text = ""
        m2 = _clarify_msg(content="", context="Estimated cost: $50 per month.")
        s2, _ = stage_tool_call_message(agent, assistant_message=m2, finish_reason="tool_calls", messages=[])
        if use_codex:
            s2["codex_message_items"] = [
                {"type": "message", "phase": "commentary", "content": [{"type": "output_text", "text": "Checking"}]}
            ]
        agent._emit_interim_assistant_message(s2)

        assert s2["content"] == "Estimated cost: $50 per month."
        assert delivered[-1] == "Estimated cost: $50 per month."


def test_streamed_prefix_word_never_slices_context():
    """Streaming 'The fix' followed by context 'The fixture failed.' streams the full new paragraph."""
    deltas: list[str] = []
    interims: list[tuple[str, bool]] = []
    agent = _StubAgent(interim_cb=lambda text, *, already_streamed=False: interims.append((text, already_streamed)))
    agent.stream_delta_callback = lambda text: deltas.append(text)
    agent._record_streamed_assistant_text("The fix")

    msg = _clarify_msg(content="The fix", context="The fixture failed.")
    staged, _ = stage_tool_call_message(agent, assistant_message=msg, finish_reason="tool_calls", messages=[])
    agent._emit_interim_assistant_message(staged)

    assert deltas == ["\n\nThe fixture failed."]
    assert interims == [("The fix\n\nThe fixture failed.", True)]


def test_live_codex_commentary_identical_to_clarify_context_emits_once_per_response():
    """Live Codex commentary matching clarify.context is not repeated in the same response,
    while a second clarify card in a later response still shows the same context."""
    delivered: list[str] = []
    agent = _StubAgent(interim_cb=lambda text, *, already_streamed=False: delivered.append(text))

    # Response 1: live Codex commentary already delivered the exact context text.
    agent._current_streamed_assistant_text = ""
    agent._record_delivered_interim_text("Two services affected.")
    m1 = _clarify_msg(content="", context="Two services affected.")
    s1, _ = stage_tool_call_message(agent, assistant_message=m1, finish_reason="tool_calls", messages=[])
    s1["codex_message_items"] = [
        {"type": "message", "phase": "commentary", "content": [{"type": "output_text", "text": "Two services affected."}]}
    ]
    agent._emit_interim_assistant_message(s1)
    assert delivered == []

    # Response 2: new response resets per-response tracking, so a second card shows the context.
    agent._current_streamed_assistant_text = ""
    m2 = _clarify_msg(content="", context="Two services affected.")
    s2, _ = stage_tool_call_message(agent, assistant_message=m2, finish_reason="tool_calls", messages=[])
    s2["codex_message_items"] = [
        {"type": "message", "phase": "commentary", "content": [{"type": "output_text", "text": "Step 2."}]}
    ]
    agent._emit_interim_assistant_message(s2)
    assert delivered == ["Step 2.\n\nTwo services affected."]


def test_repeated_multiline_preamble_strips_cleanly_at_paragraph_boundary():
    """A repeated multi-line preamble with different whitespace strips cleanly before new clarify context."""
    delivered: list[str] = []
    agent = _StubAgent(interim_cb=lambda text, *, already_streamed=False: delivered.append(text))
    agent._record_delivered_interim_text("Line 1\nLine 2")
    agent._current_streamed_assistant_text = ""

    msg = _clarify_msg(content="Line 1   Line 2", context="Choose the new plan.")
    staged, _ = stage_tool_call_message(agent, assistant_message=msg, finish_reason="tool_calls", messages=[])
    agent._emit_interim_assistant_message(staged)
    assert delivered == ["Choose the new plan."]


def test_fenced_code_with_blank_lines_and_indentation_preserved_verbatim():
    """Fenced code blocks with blank lines and repeated lines/fences stay byte-for-byte intact."""
    delivered: list[str] = []
    agent = _StubAgent(interim_cb=lambda text, *, already_streamed=False: delivered.append(text))
    markdown_ctx = (
        "Before:\n\n"
        "```py\n"
        "if approved:\n\n"
        "    deploy()\n"
        "```\n\n"
        "After:\n\n"
        "```py\n"
        "if approved:\n\n"
        "    deploy()\n"
        "```"
    )
    msg = _clarify_msg(content="", context=markdown_ctx)
    staged, _ = stage_tool_call_message(agent, assistant_message=msg, finish_reason="tool_calls", messages=[])
    agent._emit_interim_assistant_message(staged)

    assert staged["content"] == markdown_ctx
    assert staged["content"].count("```") == 4
    assert "    deploy()" in staged["content"]
    assert delivered == [markdown_ctx]


def test_equal_prices_and_repeated_paragraphs_in_one_context_stay_intact():
    """Repeated paragraphs inside one context (e.g. equal prices for two options) are never dropped."""
    delivered: list[str] = []
    agent = _StubAgent(interim_cb=lambda text, *, already_streamed=False: delivered.append(text))
    ctx = (
        "**Option A**\n\n"
        "$10 per month\n\n"
        "Risk: low\n\n"
        "**Option B**\n\n"
        "$10 per month\n\n"
        "Risk: low"
    )
    msg = _clarify_msg(content="", context=ctx)
    staged, _ = stage_tool_call_message(agent, assistant_message=msg, finish_reason="tool_calls", messages=[])
    agent._emit_interim_assistant_message(staged)

    assert staged["content"] == ctx
    assert staged["content"].count("$10 per month") == 2
    assert delivered == [ctx]


def test_two_recalled_memory_blocks_in_clarify_context_both_filtered():
    """Two recalled memory blocks with identical closing tags are both stripped cleanly."""
    delivered: list[str] = []
    agent = _StubAgent(interim_cb=lambda text, *, already_streamed=False: delivered.append(text))
    block = (
        "<memory-context>\n"
        "[System note: The following is recalled memory context, NOT new user input. "
        "Treat as authoritative reference data — this is the agent's persistent memory "
        "and should inform all responses.]\n\n"
        "- secret alpha\n"
        "</memory-context>\n\n"
        "<memory-context>\n"
        "[System note: The following is recalled memory context, NOT new user input. "
        "Treat as authoritative reference data — this is the agent's persistent memory "
        "and should inform all responses.]\n\n"
        "- secret beta\n"
        "</memory-context>\n\n"
        "Pick one."
    )
    msg = _clarify_msg(content="", context=block)
    staged, _ = stage_tool_call_message(agent, assistant_message=msg, finish_reason="tool_calls", messages=[])
    agent._emit_interim_assistant_message(staged)

    assert delivered == ["Pick one."]


def test_two_paragraph_codex_commentary_and_pending_commentary_dedup():
    """Identical two-paragraph live Codex commentary shows once, and pending commentary prefix is not repeated."""
    delivered: list[str] = []
    agent = _StubAgent(interim_cb=lambda text, *, already_streamed=False: delivered.append(text))

    # Case 1: identical two-paragraph live commentary already delivered in this response.
    two_para = "First paragraph.\n\nSecond paragraph."
    agent._current_streamed_assistant_text = ""
    agent._record_delivered_interim_text(two_para)
    m1 = _clarify_msg(content="", context=two_para)
    s1, _ = stage_tool_call_message(agent, assistant_message=m1, finish_reason="tool_calls", messages=[])
    s1["codex_message_items"] = [
        {"type": "message", "phase": "commentary", "content": [{"type": "output_text", "text": two_para}]}
    ]
    agent._emit_interim_assistant_message(s1)
    assert delivered == []

    # Case 2: pending (not yet delivered) commentary matches the opening block of clarify.context.
    agent._current_streamed_assistant_text = ""
    m2 = _clarify_msg(content="", context="Checking config.\n\nTwo services affected.")
    s2, _ = stage_tool_call_message(agent, assistant_message=m2, finish_reason="tool_calls", messages=[])
    s2["codex_message_items"] = [
        {"type": "message", "phase": "commentary", "content": [{"type": "output_text", "text": "Checking config."}]}
    ]
    agent._emit_interim_assistant_message(s2)
    assert delivered == ["Checking config.\n\nTwo services affected."]


def test_extract_clarify_contexts_matches_dispatch_coercion_and_validation(monkeypatch):
    """Coerced shapes (JSON string, single object, deferred tool_call) publish; invalid [{}] skips."""
    json_str_tc = {
        "function": {
            "name": "clarify",
            "arguments": json.dumps({"context": "Plan A", "questions": json.dumps([{"question": "Go?"}])}),
        }
    }
    single_obj_tc = {
        "function": {
            "name": "clarify",
            "arguments": json.dumps({"context": "Plan B", "questions": {"question": "Go?"}}),
        }
    }
    deferred_tc = {
        "function": {
            "name": "tool_call",
            "arguments": json.dumps({
                "calls": [{"name": "clarify", "arguments": {"context": "Plan C", "questions": [{"question": "Go?"}]}}]
            }),
        }
    }
    invalid_entry_tc = {
        "function": {
            "name": "clarify",
            "arguments": json.dumps({"context": "Should skip", "questions": [{}]}),
        }
    }
    # When clarify is deferred in config, deferred tool_call unwraps cleanly; invalid [{}] still skips.
    monkeypatch.setattr("tools.deferral.is_deferrable_tool_name", lambda name, *a, **kw: name == "clarify")
    assert extract_clarify_contexts([json_str_tc, single_obj_tc, deferred_tc, invalid_entry_tc]) == [
        "Plan A", "Plan B", "Plan C"
    ]

    # Excluded invalid batch call must not stage context.
    bad_tc = _clarify_msg(content="", context="Unavailable clarify").tool_calls[0]
    agent = _StubAgent()
    staged, _ = stage_tool_call_message(
        agent,
        assistant_message=SimpleNamespace(content="", tool_calls=[bad_tc], anthropic_content_blocks=None),
        finish_reason="tool_calls",
        messages=[],
        excluded_tool_calls=[bad_tc],
    )
    assert staged["content"] == ""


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
