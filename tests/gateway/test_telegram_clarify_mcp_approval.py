"""Regression tests for #180424: Telegram clarify/MCP approval rendering.

Covers:
1. Markdown rendering via ``format_message`` (MarkdownV2) instead of raw HTML-escaped Markdown.
2. Choice labels directly on inline buttons when all choices fit, with numbered body fallback
   when any choice is too wide or multiline.
3. Omitting the "Other (type answer)" button (and refusing ``cl:<id>:other``) for fixed-option
   MCP elicitation prompts (enum, boolean, multi-select, consent) while preserving it for
   ordinary clarify questions.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from approval import clarify_gateway as cm
from gateway.config import PlatformConfig
from plugins.platforms.telegram import adapter as tg_adapter
from plugins.platforms.telegram.adapter import ParseMode, TelegramAdapter
from plugins.platforms.telegram.telegram_clarify_binding import ClarifyPrompt
from tools.mcp.elicitation import ask_consent, ask_form


@contextmanager
def _stub_keyboard_if_mocked():
    """Keep button inspection working whether python-telegram-bot is installed or MagicMock'd."""
    if isinstance(tg_adapter.InlineKeyboardMarkup, MagicMock):
        with (
            patch.object(
                tg_adapter, "InlineKeyboardButton",
                lambda text, callback_data: SimpleNamespace(text=text, callback_data=callback_data),
            ),
            patch.object(
                tg_adapter, "InlineKeyboardMarkup",
                lambda rows: SimpleNamespace(inline_keyboard=rows),
            ),
        ):
            yield
    else:
        yield


@pytest.fixture(autouse=True)
def _ensure_inspectable_keyboards():
    with _stub_keyboard_if_mocked():
        yield


def _make_adapter() -> TelegramAdapter:
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="test-token", extra={}))
    adapter._bot = AsyncMock()
    adapter._app = MagicMock()
    return adapter


def _clear_clarify_state() -> None:
    with cm._lock:
        cm._entries.clear()
        cm._session_index.clear()


def _button_rows(markup) -> list[list[tuple[str, str]]]:
    """Extract ``[(text, callback_data), ...]`` per row from a PTB or stub InlineKeyboardMarkup."""
    return [
        [(btn.text, btn.callback_data) for btn in row]
        for row in markup.inline_keyboard
    ]


class TestTelegramClarifyFormattingAndButtons:
    def setup_method(self):
        _clear_clarify_state()

    @pytest.mark.asyncio
    async def test_renders_markdown_via_format_message_not_literal_html(self):
        adapter = _make_adapter()
        msg = MagicMock(message_id=201, chat_id=12345, message_thread_id=None)
        adapter._bot.send_message = AsyncMock(return_value=msg)
        question = (
            "gmail asks: Archive this email?\n\n"
            "**From:** Alice\n"
            "**Link:** [Open thread](https://mail.google.com/mail/u/0/#inbox/123)\n"
            "Action: `unlabel_message` (`INBOX`)"
        )

        result = await adapter.send_clarify(
            chat_id="12345",
            question=question,
            choices=["Allow once", "Don't allow"],
            clarify_id="cid-md",
            session_key="sk-md",
        )

        assert result.success is True
        kwargs = adapter._bot.send_message.call_args[1]
        assert kwargs["parse_mode"] == ParseMode.MARKDOWN_V2
        text = kwargs["text"]
        assert "**From:**" not in text
        assert "*From:*" in text
        assert "[Open thread](https://mail.google.com/mail/u/0/#inbox/123)" in text
        assert "`unlabel_message`" in text

    @pytest.mark.asyncio
    async def test_short_choices_label_buttons_directly_without_body_list(self):
        adapter = _make_adapter()
        msg = MagicMock(message_id=202, chat_id=12345, message_thread_id=None)
        adapter._bot.send_message = AsyncMock(return_value=msg)

        await adapter.send_clarify(
            chat_id="12345",
            question="Allow gmail to run `unlabel_message`?",
            choices=["Allow once", "Don't allow"],
            clarify_id="cid-short",
            session_key="sk-short",
        )

        kwargs = adapter._bot.send_message.call_args[1]
        assert "1\\. Allow once" not in kwargs["text"]
        assert "1. Allow once" not in kwargs["text"]
        rows = _button_rows(kwargs["reply_markup"])
        assert rows[0] == [("Allow once", "cl:cid-short:0")]
        assert rows[1] == [("Don't allow", "cl:cid-short:1")]
        assert rows[2][0][1] == "cl:cid-short:other"

    @pytest.mark.asyncio
    async def test_long_or_wide_choices_fall_back_to_numbered_buttons_and_escaped_body(self):
        adapter = _make_adapter()
        msg = MagicMock(message_id=203, chat_id=12345, message_thread_id=None)
        adapter._bot.send_message = AsyncMock(return_value=msg)
        long_opt = "Keep existing *raw_config* behavior and defer migration to v2.0"

        await adapter.send_clarify(
            chat_id="12345",
            question="Choose strategy",
            choices=[long_opt, "Cancel"],
            clarify_id="cid-long",
            session_key="sk-long",
        )

        kwargs = adapter._bot.send_message.call_args[1]
        assert kwargs["parse_mode"] == ParseMode.MARKDOWN_V2
        text = kwargs["text"]
        assert "1\\. " in text
        assert "\\*raw\\_config\\*" in text
        assert "2\\. Cancel" in text
        rows = _button_rows(kwargs["reply_markup"])
        assert rows[0] == [("1", "cl:cid-long:0")]
        assert rows[1] == [("2", "cl:cid-long:1")]

        # East-Asian wide characters count as 2 display columns.
        wide_cjk = "选项" * 12  # 24 codepoints, 48 display columns
        await adapter.send_clarify(
            chat_id="12345",
            question="选哪一个",
            choices=[wide_cjk, "取消"],
            clarify_id="cid-cjk",
            session_key="sk-cjk",
        )
        cjk_kwargs = adapter._bot.send_message.call_args[1]
        assert wide_cjk in cjk_kwargs["text"]
        assert _button_rows(cjk_kwargs["reply_markup"])[0] == [("1", "cl:cid-cjk:0")]

    @pytest.mark.asyncio
    async def test_fixed_option_clarify_omits_other_button_and_rejects_other_callback(self):
        adapter = _make_adapter()
        msg = MagicMock(message_id=204, chat_id=12345, message_thread_id=None, text="Allow?")
        msg.chat.type = "private"
        adapter._bot.send_message = AsyncMock(return_value=msg)
        entry = cm.register(
            "cid-fixed", "sk-fixed", "Allow?", ["Allow once", "Don't allow"], allow_other=False,
        )

        await adapter.send_clarify(
            chat_id="12345",
            question="Allow?",
            choices=["Allow once", "Don't allow"],
            clarify_id="cid-fixed",
            session_key="sk-fixed",
        )

        rows = _button_rows(adapter._bot.send_message.call_args[1]["reply_markup"])
        assert rows == [
            [("Allow once", "cl:cid-fixed:0")],
            [("Don't allow", "cl:cid-fixed:1")],
        ]

        # A forged "cl:cid-fixed:other" callback must not flip a fixed-option prompt into text capture.
        query = AsyncMock()
        query.data = "cl:cid-fixed:other"
        query.message = msg
        query.from_user = MagicMock(id="777", first_name="Tester")
        update = MagicMock(callback_query=query)
        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False):
            await adapter._handle_callback_query(update, MagicMock())

        assert entry.awaiting_text is False
        assert "cid-fixed" in adapter._clarify_state
        query.edit_message_text.assert_not_called()

    @pytest.mark.asyncio
    async def test_multi_select_short_labels_markdown_hint_and_toggle_preserves_fixed_options(self):
        adapter = _make_adapter()
        msg = MagicMock(message_id=205, chat_id=12345, message_thread_id=None, text="Pick scopes")
        msg.chat.type = "private"
        adapter._bot.send_message = AsyncMock(return_value=msg)
        cm.register(
            "cid-ms", "sk-ms", "Pick scopes", ["read", "write"],
            multi_select=True, allow_other=False,
        )

        await adapter.send_clarify(
            chat_id="12345",
            question="Pick **scopes**",
            choices=["read", "write"],
            clarify_id="cid-ms",
            session_key="sk-ms",
        )

        kwargs = adapter._bot.send_message.call_args[1]
        assert kwargs["parse_mode"] == ParseMode.MARKDOWN_V2
        assert "<i>" not in kwargs["text"]
        assert "*scopes*" in kwargs["text"]
        rows = _button_rows(kwargs["reply_markup"])
        assert rows[0] == [("☐ read", "cl:cid-ms:t0")]
        assert rows[1] == [("☐ write", "cl:cid-ms:t1")]
        assert len(rows) == 3  # read, write, Send — no Other
        assert rows[2][0][1] == "cl:cid-ms:go"

        # Toggling item 0 keeps choice labels and keeps Other omitted.
        query = AsyncMock()
        query.data = "cl:cid-ms:t0"
        query.message = msg
        query.from_user = MagicMock(id="777", first_name="Tester")
        adapter._clarify_state["cid-ms"] = ClarifyPrompt.from_sent("sk-ms", msg)
        update = MagicMock(callback_query=query)
        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False):
            await adapter._handle_callback_query(update, MagicMock())

        toggled_rows = _button_rows(query.edit_message_reply_markup.call_args.kwargs["reply_markup"])
        assert toggled_rows[0] == [("☑ read", "cl:cid-ms:t0")]
        assert toggled_rows[1] == [("☐ write", "cl:cid-ms:t1")]
        assert len(toggled_rows) == 3
        assert toggled_rows[2][0][1] == "cl:cid-ms:go"


class TestMcpElicitationAllowOtherFlag:
    def test_fixed_option_elicitation_fields_set_allow_other_false(self):
        seen: list[list[dict]] = []

        def fake_asker(questions):
            seen.append(questions)
            answers = {}
            for q in questions:
                choices = q.get("choices")
                if q.get("multi_select") and choices:
                    answers[q["qid"]] = f'["{choices[0]}"]'
                elif choices:
                    answers[q["qid"]] = choices[0]
                else:
                    answers[q["qid"]] = "hello"
            return {"outcome": "submitted", "answers": answers}

        schema = {
            "type": "object",
            "required": ["decision", "confirm", "scopes", "note"],
            "properties": {
                "decision": {
                    "type": "string",
                    "title": "Decision",
                    "enum": ["allow_once", "deny"],
                    "enumNames": ["Allow once", "Don't allow"],
                },
                "confirm": {"type": "boolean", "title": "Confirm"},
                "scopes": {
                    "type": "array",
                    "title": "Scopes",
                    "items": {"type": "string", "enum": ["read", "write"]},
                },
                "note": {"type": "string", "title": "Note"},
            },
        }

        outcome = ask_form(fake_asker, "gmail", "Archive email?", schema)
        assert outcome.action == "accept"
        qs = seen[0]
        assert qs[0]["choices"] == ["Allow once", "Don't allow"]
        assert qs[0]["allow_other"] is False
        assert qs[1]["choices"] == ["Yes", "No"]
        assert qs[1]["allow_other"] is False
        assert qs[2]["choices"] == ["read", "write"]
        assert qs[2]["allow_other"] is False
        assert qs[3]["choices"] is None
        assert qs[3]["allow_other"] is True

        seen.clear()
        consent = ask_consent(fake_asker, "Allow **unlabel_message**?")
        assert consent.action == "accept"
        assert seen[0][0]["allow_other"] is False

    def test_mcp_approval_end_to_end_through_turn_runner_to_telegram(self):
        """Full path: MCP ask_form -> TurnRunner._clarify_callback_sync -> TelegramAdapter.send_clarify."""
        import asyncio
        from types import SimpleNamespace
        from gateway.run_turn_runner import TurnRunner

        _clear_clarify_state()
        adapter = _make_adapter()
        msg = MagicMock(message_id=301, chat_id=12345, message_thread_id=None)
        adapter._bot.send_message = AsyncMock(return_value=msg)

        runner: Any = object.__new__(TurnRunner)
        runner._approval_owner = None
        runner._ctx = SimpleNamespace(
            _status_adapter=adapter, _status_chat_id="12345", _status_thread_metadata={},
            session_key="sk-e2e", stream_consumer_holder=[None], source=None,
        )
        runner._close_native_stream_boundary = lambda *a, **k: True

        class _Fut:
            def __init__(self, r):
                self._r = r

            def result(self, timeout=None):
                return self._r

        def _schedule(coro, _label, loop=None):
            res = asyncio.run(coro)
            # Simulate the user tapping "Allow once" right after the card is sent.
            pending = cm.get_pending_for_session("sk-e2e", include_choice_prompts=True)
            if pending is not None:
                cm.resolve_gateway_clarify(pending.clarify_id, "Allow once")
            return _Fut(res)

        runner._schedule = _schedule

        schema = {
            "type": "object",
            "required": ["approval"],
            "properties": {
                "approval": {
                    "type": "string",
                    "title": "Approve action",
                    "enum": ["allow_once", "deny"],
                    "enumNames": ["Allow once", "Don't allow"],
                }
            },
        }
        outcome = ask_form(
            runner._clarify_callback_sync,
            "gmail",
            "Archive email **From:** Alice ([view](https://mail.google.com/mail/u/0/#inbox/1))",
            schema,
        )

        assert outcome.action == "accept"
        assert outcome.content == {"approval": "allow_once"}
        kwargs = adapter._bot.send_message.call_args[1]
        assert kwargs["parse_mode"] == ParseMode.MARKDOWN_V2
        assert "**From:**" not in kwargs["text"]
        assert "*From:*" in kwargs["text"]
        assert "[view](https://mail.google.com/mail/u/0/#inbox/1)" in kwargs["text"]
        rows = _button_rows(kwargs["reply_markup"])
        assert [row[0][0] for row in rows] == ["Allow once", "Don't allow"]

    def test_mark_awaiting_text_preserves_other_adapters_on_fixed_option_forms(self):
        """Adapters that still render an Other button (Slack, Discord, WhatsApp Cloud, relay)
        rely on mark_awaiting_text(..., literal=True) succeeding; Telegram refuses forged taps
        in its own callback handler."""
        _clear_clarify_state()
        entry = cm.register(
            "cid-other-plat", "sk-other-plat", "Pick env", ["staging", "production"],
            allow_other=False,
        )
        assert cm.mark_awaiting_text("cid-other-plat", literal=True) is True
        assert entry.awaiting_text is True
        assert entry.literal_text is True


class TestTelegramMcpPermissionFormApprovalCard:
    """#180424 + #178249: in a chat, ElicitationHandler._ask routes allow_once permission forms
    to the approval card (kind='mcp_form') rather than send_clarify."""

    @pytest.mark.asyncio
    async def test_elicitation_handler_permission_form_renders_markdown_on_telegram_card(self, monkeypatch):
        import asyncio
        from approval import context as approval_ctx
        from approval import gate as approval_gate
        from gateway.platforms.base_exec_approval import approval_kind_of, with_approval_kind
        from tools.mcp.elicitation import ElicitationHandler

        adapter = _make_adapter()
        msg = MagicMock(message_id=401, chat_id=12345, message_thread_id=None)
        adapter._bot.send_message = AsyncMock(return_value=msg)

        monkeypatch.setattr(approval_ctx, "_is_gateway_approval_context", lambda: True)
        monkeypatch.setattr(approval_ctx, "is_local_interactive_session", lambda: False)
        monkeypatch.setattr(approval_ctx, "_is_single_query_approval_context", lambda: False)
        monkeypatch.setattr(approval_ctx, "get_current_session_key", lambda default="": "sk-perm")

        captured: list[dict] = []

        def fake_notify(approval_data):
            captured.append(approval_data)
            kind = approval_kind_of(approval_data)
            assert kind == "mcp_form"
            asyncio.run(with_approval_kind(kind, adapter.send_exec_approval(
                chat_id="12345",
                command=approval_data["command"],
                session_key="sk-perm",
                description=approval_data["description"],
                allow_session=approval_data.get("allow_session", False),
                allow_permanent=approval_data.get("allow_permanent", False),
                request_id=approval_data.get("request_id"),
                audience="Only @alice can answer this prompt.",
            )))
            approval_gate.resolve_gateway_approval("sk-perm", "once")

        monkeypatch.setattr(approval_gate, "_gateway_notify_cb", lambda _sk: fake_notify)

        schema = {
            "type": "object",
            "required": ["approval"],
            "properties": {
                "approval": {
                    "type": "string",
                    "title": "Approve action",
                    "enum": ["allow_once", "deny"],
                    "enumNames": ["Allow once", "Don't allow"],
                }
            },
        }
        handler = ElicitationHandler("gmail", {})
        outcome = await asyncio.to_thread(
            handler._ask,
            "Archive email?\n\n**From:** Alice\n[Open thread](https://mail.google.com/mail/u/0/#inbox/1)\nTool: `unlabel_message`",
            schema,
        )

        assert outcome.action == "accept"
        assert outcome.content == {"approval": "allow_once"}
        kwargs = adapter._bot.send_message.call_args[1]
        assert kwargs["parse_mode"] == ParseMode.MARKDOWN_V2
        text = kwargs["text"]
        assert "<pre>" not in text
        assert "**From:**" not in text
        assert "*From:*" in text
        assert "[Open thread](https://mail.google.com/mail/u/0/#inbox/1)" in text
        assert "`unlabel_message`" in text
        assert "Only @alice can answer this prompt\\." in text
        rows = _button_rows(kwargs["reply_markup"])
        flat_callbacks = [cb for row in rows for _label, cb in row]
        assert any(cb.startswith("ea:once:") for cb in flat_callbacks)
        assert any(cb.startswith("ea:deny:") for cb in flat_callbacks)

    @pytest.mark.asyncio
    async def test_regular_command_approval_card_stays_verbatim_html_pre(self):
        adapter = _make_adapter()
        msg = MagicMock(message_id=402, chat_id=12345, message_thread_id=None)
        adapter._bot.send_message = AsyncMock(return_value=msg)

        await adapter.send_exec_approval(
            chat_id="12345",
            command="rm -rf **build**",
            session_key="sk-cmd",
            description="dangerous deletion",
        )

        kwargs = adapter._bot.send_message.call_args[1]
        assert kwargs["parse_mode"] == ParseMode.HTML
        assert "<pre>rm -rf **build**</pre>" in kwargs["text"]

    @pytest.mark.asyncio
    async def test_oversized_mcp_form_respects_telegram_cap(self):
        from gateway.platforms.base import utf16_len
        from gateway.platforms.base_exec_approval import with_approval_kind

        adapter = _make_adapter()
        msg = MagicMock(message_id=403, chat_id=12345, message_thread_id=None)
        adapter._bot.send_message = AsyncMock(return_value=msg)

        await with_approval_kind("mcp_form", adapter.send_exec_approval(
            chat_id="12345",
            command="detail. " * 600,
            session_key="sk-big",
            description="MCP server 'gmail' requested confirmation",
            allow_session=False,
            allow_permanent=False,
        ))

        kwargs = adapter._bot.send_message.call_args[1]
        assert utf16_len(kwargs["text"]) <= adapter.MAX_MESSAGE_LENGTH


