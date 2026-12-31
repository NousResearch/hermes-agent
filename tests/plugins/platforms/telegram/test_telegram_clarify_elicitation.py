"""A Telegram clarify card for an MCP elicitation renders the server's markdown and offers only
the schema's own choices (issue #180424): the card HTML-escaped the question, so `**From:**` and
`[text](url)` showed literally, numbered the buttons, and appended an "Other (type answer)" button
whose answer the elicitation schema then rejects."""
from types import SimpleNamespace

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_question_html import question_text_html

ELICITATION_QUESTION = "Gmail asks: archive this email?\n\nLabel: **From:** the sender row (one of: INBOX, Receipts; required)"


def _adapter(monkeypatch, captured):
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t"))

    async def fake_send_prompt(what, chat_id, metadata, build, *, parse_mode=None, thread_id=None):
        captured["text"], captured["keyboard"], _remember = build()
        captured["parse_mode"] = parse_mode
        return SimpleNamespace(success=True, message_id=1)

    monkeypatch.setattr(adapter, "_send_prompt", fake_send_prompt)
    return adapter


def _buttons(keyboard):
    return [button.text for row in keyboard.inline_keyboard for button in row]


def test_question_markdown_renders_as_html(monkeypatch):
    captured: dict = {}
    adapter = _adapter(monkeypatch, captured)
    import asyncio

    asyncio.run(adapter.send_clarify("c1", "**From:** see [the docs](https://example.test/x)", None, "abc123", "route"))
    assert captured["parse_mode"].value == "HTML" if hasattr(captured["parse_mode"], "value") else captured["parse_mode"] == "HTML"
    assert "<b>From:</b>" in captured["text"]
    assert '<a href="https://example.test/x">the docs</a>' in captured["text"]
    assert "**" not in captured["text"]
    # raw HTML in the question never survives
    asyncio.run(adapter.send_clarify("c1", "<script>alert(1)</script> hi", None, "abc124", "route"))
    assert "<script>" not in captured["text"]


def test_agent_clarify_keeps_numbered_buttons_and_other(monkeypatch):
    captured: dict = {}
    adapter = _adapter(monkeypatch, captured)
    import asyncio

    asyncio.run(adapter.send_clarify("c1", "Deploy where?", ["staging", "production"], "abc125", "route"))
    labels = _buttons(captured["keyboard"])
    assert labels == ["1", "2", "✏️ Other (type answer)"]
    assert all(button.callback_data.startswith("cl:abc125:") for row in captured["keyboard"].inline_keyboard for button in row)


def test_fixed_choices_label_buttons_and_drop_other(monkeypatch):
    captured: dict = {}
    adapter = _adapter(monkeypatch, captured)
    import asyncio

    asyncio.run(adapter.send_clarify("c1", ELICITATION_QUESTION, ["INBOX", "Receipts"], "abc126", "route",
                                     fixed_choices=True))
    assert "1. INBOX" in captured["text"]  # the numbered list stays for typed replies
    labels = _buttons(captured["keyboard"])
    assert labels == ["INBOX", "Receipts"]
    assert not any("Other" in label for label in labels)


def test_long_choice_labels_are_truncated(monkeypatch):
    captured: dict = {}
    adapter = _adapter(monkeypatch, captured)
    import asyncio

    long_label = "x" * 200
    asyncio.run(adapter.send_clarify("c1", ELICITATION_QUESTION, [long_label], "abc127", "route",
                                     fixed_choices=True))
    assert _buttons(captured["keyboard"]) == ["x" * 32]


def test_elicitation_questions_are_marked_fixed_choices():
    """The form asker's questions carry fixed_choices for every field with offered choices; the
    clarify TOOL's questions never do, so plain clarifies keep their "Other"."""
    from tools.mcp.elicitation import _question, parse_form

    schema = {"properties": {"label": {"type": "string", "title": "Label", "enum": ["INBOX", "Receipts"]},
                             "note": {"type": "string", "title": "Note"}}}
    fields = parse_form(schema)
    label_q = _question(fields[0], "Gmail asks: archive?", "")
    note_q = _question(fields[1], "", "")
    assert label_q["fixed_choices"] is True and label_q["choices"] == ["INBOX", "Receipts"]
    assert note_q["fixed_choices"] is False and note_q["choices"] is None


def test_question_text_html_edge_cases():
    assert question_text_html("a * b ** c") == "a * b ** c"  # no fake emphasis
    assert question_text_html("see `x = 1` now") == "see <code>x = 1</code> now"
    assert question_text_html("") == ""
    assert "<a" not in question_text_html("[x](javascript:alert(1))")  # non-http scheme stays text
