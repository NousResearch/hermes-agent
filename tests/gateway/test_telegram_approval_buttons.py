"""Tests for Telegram inline keyboard approval buttons."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.i18n import t
from gateway.platforms.base import unauthorized_action_notice, utf16_len

# ---------------------------------------------------------------------------
# Ensure the repo root is importable
# ---------------------------------------------------------------------------
_repo = str(Path(__file__).resolve().parents[2])
if _repo not in sys.path:
    sys.path.insert(0, _repo)


from plugins.platforms.telegram.adapter import TelegramAdapter
from gateway.config import Platform, PlatformConfig


def _make_adapter(extra=None):
    """Create a TelegramAdapter with mocked internals."""
    config = PlatformConfig(enabled=True, token="test-token", extra=extra or {})
    adapter = TelegramAdapter(config)
    adapter._bot = AsyncMock()
    adapter._app = MagicMock()
    return adapter


class _AuthRunner:
    """Minimal runner shim for callback auth tests."""

    def __init__(self, authorized: bool):
        self.authorized = authorized
        self.last_source = None

    async def _handle_message(self, event):
        return None

    def _is_user_authorized(self, source):
        self.last_source = source
        return self.authorized


# ===========================================================================
# send_exec_approval — inline keyboard buttons
# ===========================================================================

class TestTelegramExecApproval:
    """Test the send_exec_approval method sends InlineKeyboard buttons."""

    @pytest.mark.asyncio
    async def test_sends_inline_keyboard(self):
        adapter = _make_adapter()
        mock_msg = MagicMock()
        mock_msg.message_id = 42
        adapter._bot.send_message = AsyncMock(return_value=mock_msg)

        result = await adapter.send_exec_approval(
            chat_id="12345",
            command="rm -rf /important",
            session_key="agent:main:telegram:group:12345:99",
            description="dangerous deletion",
        )

        assert result.success is True
        assert result.message_id == "42"

        adapter._bot.send_message.assert_called_once()
        kwargs = adapter._bot.send_message.call_args[1]
        assert kwargs["chat_id"] == 12345
        assert "rm -rf /important" in kwargs["text"]
        assert "dangerous deletion" in kwargs["text"]
        assert kwargs["reply_markup"] is not None  # InlineKeyboardMarkup

    @pytest.mark.asyncio
    @pytest.mark.parametrize("smart_denied", [False, True])
    async def test_oversized_escaped_approval_text_keeps_inline_keyboard(self, smart_denied):
        """The rendered HTML card (escaped command + reason + framing) must fit Telegram's
        4096-char cap, otherwise the API rejects it and the gateway falls back to /approve."""
        adapter = _make_adapter()
        adapter._bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=42))

        await adapter.send_exec_approval(
            chat_id="12345",
            command="&" * 3700,  # inside the old raw budget; 5x larger once escaped
            session_key="s",
            description="<reason>" * 1000,
            smart_denied=smart_denied,
        )

        kwargs = adapter._bot.send_message.call_args.kwargs
        assert len(kwargs["text"]) <= adapter.MAX_MESSAGE_LENGTH
        assert "&amp;&amp;" in kwargs["text"] and "&lt;reason&gt;" in kwargs["text"]
        assert kwargs["reply_markup"] is not None

    @pytest.mark.asyncio
    async def test_emoji_dense_approval_card_fits_in_utf16_units(self):
        """Telegram counts UTF-16 code units (astral emoji = 2), like the adapter's chunker."""
        adapter = _make_adapter()
        adapter._bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=42))

        await adapter.send_exec_approval(chat_id="12345", command="😀" * 3000, session_key="s")

        kwargs = adapter._bot.send_message.call_args.kwargs
        assert utf16_len(kwargs["text"]) <= adapter.MAX_MESSAGE_LENGTH
        assert kwargs["reply_markup"] is not None

    @pytest.mark.asyncio
    async def test_slash_confirm_preview_fits_after_markdown_escaping(self):
        """The slash-confirm card is measured after format_message (MarkdownV2 escaping expands
        text), so a 3800-char raw message must still land under the 4096 cap."""
        adapter = _make_adapter()
        adapter._bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=42))

        await adapter.send_slash_confirm(
            chat_id="12345", title="t", message="." * 3800, session_key="s", confirm_id="c1")

        kwargs = adapter._bot.send_message.call_args.kwargs
        assert utf16_len(kwargs["text"]) <= adapter.MAX_MESSAGE_LENGTH
        assert kwargs["reply_markup"] is not None


    @pytest.mark.asyncio
    async def test_non_smart_allow_permanent_false_keeps_session(self, monkeypatch):
        adapter = _make_adapter()
        adapter._bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=42))
        buttons = []
        monkeypatch.setattr(
            "plugins.platforms.telegram.adapter.InlineKeyboardButton",
            lambda text, callback_data: buttons.append(text) or text,
        )
        monkeypatch.setattr(
            "plugins.platforms.telegram.adapter.InlineKeyboardMarkup", lambda rows: rows
        )

        await adapter.send_exec_approval(
            chat_id="12345", command="curl example.test", session_key="s",
            allow_permanent=False,
        )

        assert buttons == [t(f"platform.telegram.approval.action_{c}") for c in ("once", "session", "deny")]



    @pytest.mark.asyncio
    async def test_smart_deny_two_buttons_share_one_row(self, monkeypatch):
        """smart_deny yields 2 buttons — they pair into a single readable row."""
        adapter = _make_adapter()
        adapter._bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=42))
        captured_rows = []
        monkeypatch.setattr(
            "plugins.platforms.telegram.adapter.InlineKeyboardButton",
            lambda text, callback_data: text,
        )
        monkeypatch.setattr(
            "plugins.platforms.telegram.adapter.InlineKeyboardMarkup",
            lambda rows: captured_rows.extend(rows) or rows,
        )

        await adapter.send_exec_approval(
            chat_id="12345", command="curl example.test", session_key="s",
            allow_permanent=False, smart_denied=True,
        )

        assert captured_rows == [
            [t("platform.telegram.approval.action_once"), t("platform.telegram.approval.action_deny")],
        ]


    @pytest.mark.asyncio
    async def test_send_update_prompt_escapes_dynamic_prompt(self):
        adapter = _make_adapter()
        sent = {}

        async def mock_send_message(**kwargs):
            sent.update(kwargs)
            return SimpleNamespace(message_id=55)

        adapter._bot.send_message = AsyncMock(side_effect=mock_send_message)

        result = await adapter.send_update_prompt(
            chat_id="12345",
            prompt="Fix [issue]_1 and verify *markdown*",
            default="alpha_beta",
            metadata={"thread_id": "999"},
        )

        assert result.success is True
        assert "MARKDOWN_V2" in repr(sent["parse_mode"])
        assert "Fix \\[issue\\]\\_1" in sent["text"]
        assert "alpha\\_beta" in sent["text"]

# _handle_callback_query — approval button clicks
# ===========================================================================

class TestTelegramApprovalCallback:
    """Test the approval callback handling in _handle_callback_query."""


    @pytest.mark.asyncio
    async def test_resume_typing_after_inline_approval(self):
        """Clicking an inline approval button must un-pause the chat's typing.

        Regression for #27853: the text /approve path resumed typing, but the
        ea: callback path did not, so the typing indicator stayed gone for the
        rest of a long-running turn after a button click.
        """
        adapter = _make_adapter()
        adapter._approval_state[5] = "agent:main:telegram:group:12345:99"
        adapter._approval_request_ids[5] = "req-5"
        adapter.pause_typing_for_chat("12345")
        assert "12345" in adapter._typing_paused

        query = AsyncMock()
        query.data = "ea:once:5"
        query.message = MagicMock()
        query.message.chat_id = 12345
        query.from_user = MagicMock()
        query.from_user.first_name = "Norbert"
        query.from_user.id = "12345"
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()

        update = MagicMock()
        update.callback_query = query
        context = MagicMock()

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False):
            with patch("approval.gate.resolve_gateway_approval", return_value=1):
                await adapter._handle_callback_query(update, context)

        assert "12345" not in adapter._typing_paused


    @pytest.mark.asyncio
    async def test_approval_callback_escapes_dynamic_user_name(self):
        adapter = _make_adapter()
        adapter._approval_state[3] = "agent:main:telegram:group:12345:99"
        adapter._approval_request_ids[3] = "req-3"

        query = AsyncMock()
        query.data = "ea:once:3"
        query.message = MagicMock()
        query.message.chat_id = 12345
        query.from_user = MagicMock()
        query.from_user.first_name = "Alice_Bob"
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()

        update = MagicMock()
        update.callback_query = query
        context = MagicMock()
        query.from_user.id = "12345"

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False):
            with patch("approval.gate.resolve_gateway_approval", return_value=1):
                await adapter._handle_callback_query(update, context)

        edit_kwargs = query.edit_message_text.call_args[1]
        assert "MARKDOWN_V2" in repr(edit_kwargs["parse_mode"])
        assert "Alice\\_Bob" in edit_kwargs["text"]


    @pytest.mark.asyncio
    async def test_update_prompt_callback_not_affected(self, tmp_path):
        """Ensure update prompt callbacks still work."""
        adapter = _make_adapter()

        query = AsyncMock()
        query.data = "update_prompt:y"
        query.message = MagicMock()
        query.message.chat_id = 12345
        query.from_user = MagicMock()
        query.from_user.id = 123
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()

        update = MagicMock()
        update.callback_query = query
        context = MagicMock()

        with patch("approval.gate.resolve_gateway_approval") as mock_resolve:
            with patch("hermes_constants.get_hermes_home", return_value=tmp_path):
                # Allow the caller — the new fail-closed allowlist gate
                # (#24457) rejects empty TELEGRAM_ALLOWED_USERS, but this
                # test isn't exercising that gate; it's verifying the
                # update_prompt callback still writes the response.
                with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}):
                    await adapter._handle_callback_query(update, context)

        # Should NOT have triggered approval resolution
        mock_resolve.assert_not_called()
        assert (tmp_path / ".update_response").read_text() == "y"

    @pytest.mark.asyncio
    async def test_update_prompt_callback_rejects_unauthorized_user(self, tmp_path):
        """Update prompt buttons should honor TELEGRAM_ALLOWED_USERS."""
        adapter = _make_adapter()

        query = AsyncMock()
        query.data = "update_prompt:y"
        query.message = MagicMock()
        query.message.chat_id = 12345
        query.from_user = MagicMock()
        query.from_user.id = 222
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()

        update = MagicMock()
        update.callback_query = query
        context = MagicMock()

        with patch("hermes_constants.get_hermes_home", return_value=tmp_path):
            with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "111"}):
                await adapter._handle_callback_query(update, context)

        query.answer.assert_called_once()
        assert query.answer.call_args[1]["text"] == unauthorized_action_notice("telegram")
        query.edit_message_text.assert_not_called()
        assert not (tmp_path / ".update_response").exists()

    @pytest.mark.asyncio
    async def test_update_prompt_callback_rejects_user_blocked_by_global_allowlist(self, tmp_path):
        adapter = _make_adapter()
        runner = _AuthRunner(authorized=False)
        adapter._message_handler = runner._handle_message

        query = AsyncMock()
        query.data = "update_prompt:y"
        query.message = MagicMock()
        query.message.chat_id = 12345
        query.message.chat.type = "private"
        query.from_user = MagicMock()
        query.from_user.id = 222
        query.from_user.first_name = "Mallory"
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()

        update = MagicMock()
        update.callback_query = query
        context = MagicMock()

        with patch("hermes_constants.get_hermes_home", return_value=tmp_path):
            with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": ""}):
                await adapter._handle_callback_query(update, context)

        query.answer.assert_called_once()
        assert query.answer.call_args[1]["text"] == unauthorized_action_notice("telegram")
        query.edit_message_text.assert_not_called()
        assert not (tmp_path / ".update_response").exists()
        assert runner.last_source is not None
        assert runner.last_source.platform == Platform.TELEGRAM
        assert runner.last_source.user_id == "222"



@pytest.mark.asyncio
async def test_resolved_approval_keeps_the_request_and_appends_the_decision():
    """The resolved prompt keeps its own rendering (command + reason, minus the moot deadline line) with the
    decision appended; a prompt the appended line pushes past the cap falls back to the decision alone
    instead of keeping live buttons."""
    from telegram.error import BadRequest
    for edit_fails in (False, True):
        adapter = _make_adapter()
        adapter._approval_state[7] = "agent:main:telegram:group:12345:99"
        adapter._approval_request_ids[7] = "req-7"
        query = AsyncMock()
        query.data = "ea:once:7"
        query.message = MagicMock()
        query.message.chat_id = 12345
        prompt_html = "<b>Dangerous command</b>\n<pre>rm -rf ./build &amp;&amp; ls</pre>\nReason: delete"
        query.message.text_html = prompt_html + adapter._ea_deadline_line()  # moot once decided: dropped
        query.from_user = MagicMock(first_name="Ana & Bo", id="12345")
        query.edit_message_text = AsyncMock(side_effect=[BadRequest("Message is too long"), None] if edit_fails else None)
        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False), \
                patch("approval.gate.resolve_gateway_approval", return_value=1):
            await adapter._handle_callback_query(MagicMock(callback_query=query), MagicMock())
        final = query.edit_message_text.call_args.kwargs
        assert final["reply_markup"] is None
        if edit_fails:
            assert "MARKDOWN_V2" in repr(final["parse_mode"]) and "rm -rf" not in final["text"]
        else:
            assert final["parse_mode"] == "HTML"
            assert final["text"].startswith(prompt_html + "\n\n— ")
            assert "Ana &amp; Bo" in final["text"]


@pytest.mark.asyncio
async def test_resolved_approval_network_error_does_not_overwrite_the_prompt():
    """Only a rejected edit falls back to the decision-only text; a network error after an edit that may
    have landed must not replace the kept prompt."""
    from telegram.error import TimedOut
    adapter = _make_adapter()
    adapter._approval_state[7] = "agent:main:telegram:group:12345:99"
    adapter._approval_request_ids[7] = "req-7"
    query = AsyncMock()
    query.data = "ea:once:7"
    query.message = MagicMock(chat_id=12345, text_html="<b>Dangerous command</b>\n<pre>rm -rf ./build</pre>")
    query.from_user = MagicMock(first_name="Ana", id="12345")
    query.edit_message_text = AsyncMock(side_effect=[TimedOut("timed out"), None])
    with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False), \
            patch("approval.gate.resolve_gateway_approval", return_value=1):
        await adapter._handle_callback_query(MagicMock(callback_query=query), MagicMock())
    assert query.edit_message_text.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [1, 0])
async def test_a_tapped_schedule_card_keeps_the_schedule_wording(count):
    """The tap runs outside the runner's kind binding: the resolved schedule card must still drop the
    schedule deadline line and, when expired, not claim a command was waiting."""
    from gateway.platforms.base_exec_approval import with_approval_kind
    adapter = _make_adapter()
    adapter._bot.send_message = AsyncMock(return_value=MagicMock(message_id=42))
    plan = 'Schedule "check-in" (tomorrow at 09:00): remind me to check in'
    with patch("gateway.platforms.base_exec_approval.approval_timeout_seconds", return_value=300):
        await with_approval_kind("schedule", adapter.send_exec_approval(
            chat_id="12345", command=plan, session_key="agent:main:telegram:dm:12345", description=plan,
            request_id="req-job"))
        sent = adapter._bot.send_message.call_args.kwargs["text"]
        approval_id = next(iter(adapter._approval_state))
        query = AsyncMock()
        query.data = f"ea:once:{approval_id}"
        query.message = MagicMock(chat_id=12345, text_html=sent)
        query.from_user = MagicMock(first_name="Ana", id="12345")
        query.edit_message_text = AsyncMock()
        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False), \
                patch("approval.gate.resolve_gateway_approval_card", return_value=count):
            await adapter._handle_callback_query(MagicMock(callback_query=query), MagicMock())
    final = query.edit_message_text.call_args.kwargs["text"]
    assert "the job will NOT be created" in sent and "the job will NOT be created" not in final
    assert "no command was waiting" not in final


@pytest.mark.asyncio
async def test_a_tapped_schedule_card_keeps_its_kind_without_a_request_id():
    """The card's kind lives with the card itself, not in a store keyed by request id: a schedule card sent
    with no request id (or after any number of other cards) still resolves as a schedule card."""
    from gateway.platforms.base_exec_approval import with_approval_kind
    adapter = _make_adapter()
    adapter._bot.send_message = AsyncMock(return_value=MagicMock(message_id=42))
    plan = 'Schedule "check-in" (tomorrow at 09:00): remind me to check in'
    with patch("gateway.platforms.base_exec_approval.approval_timeout_seconds", return_value=300):
        await with_approval_kind("schedule", adapter.send_exec_approval(
            chat_id="12345", command=plan, session_key="agent:main:telegram:dm:12345", description=plan))
        query = AsyncMock()
        query.data = f"ea:once:{next(iter(adapter._approval_state))}"
        query.message = MagicMock(chat_id=12345, text_html=adapter._bot.send_message.call_args.kwargs["text"])
        query.from_user = MagicMock(first_name="Ana", id="12345")
        query.edit_message_text = AsyncMock()
        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False), \
                patch("approval.gate.resolve_gateway_approval_card", return_value=0):
            await adapter._handle_callback_query(MagicMock(callback_query=query), MagicMock())
    assert "no command was waiting" not in query.edit_message_text.call_args.kwargs["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("elapsed,repair", [(0, "ok"), (8, "rejected"), (8, "missing"), (16, "late")])
async def test_approval_keyboard_repair_shares_the_send_budget(monkeypatch, elapsed, repair):
    from plugins.platforms.telegram import adapter as telegram

    adapter = _make_adapter()
    now, budgets = [0], []
    monkeypatch.setattr(telegram, "time", SimpleNamespace(monotonic=lambda: now[0]))

    async def send(*args, **kwargs):
        now[0] += elapsed
        return SimpleNamespace(message_id=42, chat_id=12345, reply_markup=None)

    async def edit(**kwargs):
        assert (kwargs["chat_id"], kwargs["message_id"]) == (12345, 42)
        if repair == "rejected":
            raise RuntimeError("keyboard refused")
        return SimpleNamespace(reply_markup=None if repair == "missing" else kwargs["reply_markup"])

    async def bounded(coro, timeout, **kwargs):
        budgets.append(timeout)
        return await coro

    monkeypatch.setattr(telegram, "_await_with_thread_deadline", bounded)
    monkeypatch.setattr(telegram, "InlineKeyboardMarkup", lambda rows: SimpleNamespace(inline_keyboard=rows))
    adapter._send_control_message = send
    adapter._bot.edit_message_reply_markup.side_effect = edit
    receipt = await adapter.send_exec_approval(chat_id="12345", command="test", session_key="s", request_id="req")
    assert receipt.success is (repair == "ok")
    assert budgets == ([] if elapsed >= 10 else [10 - elapsed])
    if not receipt.success:
        assert not (adapter._approval_state or adapter._approval_request_ids or adapter._approval_kinds)


@pytest.mark.asyncio
@pytest.mark.parametrize("deny_only", [True, False])
async def test_approval_hint_is_localized_and_never_adds_an_action(monkeypatch, deny_only):
    monkeypatch.setenv("HERMES_LANGUAGE", "zh-hant")
    adapter = _make_adapter()
    adapter._bot.send_message.return_value = MagicMock(message_id=42)
    command = "```" + "x" * 5000 if deny_only else "test"
    await adapter.send_exec_approval(chat_id="12345", command=command, session_key="s")
    body = adapter._bot.send_message.await_args.kwargs["text"]
    assert utf16_len(body) <= 4096
    assert ("/approve" in body) is not deny_only
    if not deny_only:
        assert "/deny" in body and "執行一次" in body


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False])
async def test_unsent_approval_drops_every_callback_field(cancel):
    import asyncio

    adapter = _make_adapter()
    adapter._bot.send_message.side_effect = asyncio.CancelledError() if cancel else RuntimeError("transport unavailable")
    posting = adapter.send_exec_approval(chat_id="12345", command="test", session_key="s", request_id="req")
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await posting
    else:
        assert not (await posting).success
    assert not (adapter._approval_state or adapter._approval_request_ids or adapter._approval_kinds)
