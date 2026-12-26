"""Native Telegram checklists (telegram.extra.checklist_emoji).

A reply that is exactly one markdown task list is sent through Bot API ``sendChecklist``
on a connected business account; everything else — including a bot without a business
connection and any API rejection — keeps the existing MarkdownV2/rich rendering.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_checklist import (
    MAX_TASKS,
    build_checklist,
    maybe_send_checklist,
    parse_checklist,
)

TASK_LIST = "## Sprint\n\n- [x] Ship the parser\n- [ ] Wire the adapter\n- [>] Review"
UNTITLED = "- [ ] first\n- [x] second"


class BadRequest(Exception):
    pass


def _make_adapter(extra=None, connection="bc-1"):
    adapter = TelegramAdapter(PlatformConfig(
        enabled=True, token="fake-token", extra={"checklist_emoji": "✅", **(extra or {})}))
    adapter._checklist_business_connection_id = connection
    bot = MagicMock()
    bot.do_api_request = AsyncMock(return_value={"message_id": 55})
    bot.send_message = AsyncMock(return_value=MagicMock(message_id=1))
    bot.send_chat_action = AsyncMock()
    bot.edit_message_text = AsyncMock(return_value=MagicMock(message_id=1))
    adapter._bot = bot
    return adapter


class TestParseChecklist:
    def test_titled_list(self):
        draft = parse_checklist(TASK_LIST)

        assert draft.title == "Sprint"
        assert draft.tasks == ((True, "Ship the parser"), (False, "Wire the adapter"), (False, "Review"))

    def test_untitled_list(self):
        draft = parse_checklist(UNTITLED)

        assert draft.title is None
        assert draft.tasks == ((False, "first"), (True, "second"))

    def test_bold_title(self):
        assert parse_checklist("**Release plan**\n- [ ] ship").title == "Release plan"

    def test_prose_is_rejected(self):
        assert parse_checklist("- [ ] task\n\nDone after that.") is None
        assert parse_checklist("- [ ] task\nA paragraph between items.") is None
        assert parse_checklist("plain reply") is None

    def test_empty_and_oversized_are_rejected(self):
        assert parse_checklist("") is None
        assert parse_checklist("\n\n") is None
        many = "\n".join(f"- [ ] task {i}" for i in range(MAX_TASKS + 1))
        assert parse_checklist(many) is None


class TestBuildChecklist:
    def test_completed_items_keep_the_emoji(self):
        adapter = _make_adapter()
        checklist = build_checklist(adapter, parse_checklist(TASK_LIST), "✅")

        assert checklist["title"] == adapter.format_message("Sprint")
        assert [task["id"] for task in checklist["tasks"]] == [1, 2, 3]
        assert checklist["tasks"][0]["text"].startswith("✅ ")
        assert "Ship the parser" in checklist["tasks"][0]["text"]
        assert not checklist["tasks"][1]["text"].startswith("✅")

    def test_overlong_task_falls_back(self):
        adapter = _make_adapter()
        draft = parse_checklist(f"- [ ] {'a' * 120}")

        assert build_checklist(adapter, draft, "✅") is None


class TestMaybeSendChecklist:
    @pytest.mark.asyncio
    async def test_native_send_on_business_connection(self):
        adapter = _make_adapter()

        result = await maybe_send_checklist(adapter, "4242", TASK_LIST, "77", {"notify": True})

        assert result is not None and result.success
        args, kwargs = adapter._bot.do_api_request.call_args
        assert args[0] == "sendChecklist"
        payload = kwargs["api_kwargs"]
        assert payload["business_connection_id"] == "bc-1"
        assert payload["chat_id"] == 4242
        assert payload["reply_to_message_id"] == 77
        assert payload["checklist"]["title"] == adapter.format_message("Sprint")

    @pytest.mark.asyncio
    async def test_metadata_connection_overrides_the_learned_one(self):
        adapter = _make_adapter()

        await maybe_send_checklist(
            adapter, "4242", TASK_LIST, None, {"business_connection_id": "bc-9"})

        assert adapter._bot.do_api_request.call_args.kwargs["api_kwargs"]["business_connection_id"] == "bc-9"

    @pytest.mark.asyncio
    async def test_off_without_emoji(self):
        adapter = _make_adapter({"checklist_emoji": ""})
        assert await maybe_send_checklist(adapter, "4242", TASK_LIST, None, None) is None
        adapter._bot.do_api_request.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_no_business_connection_falls_back(self):
        adapter = _make_adapter(connection="")
        assert await maybe_send_checklist(adapter, "4242", TASK_LIST, None, None) is None

    @pytest.mark.asyncio
    async def test_streaming_preview_is_skipped(self):
        adapter = _make_adapter()
        assert await maybe_send_checklist(
            adapter, "4242", TASK_LIST, None, {"expect_edits": True}) is None

    @pytest.mark.asyncio
    async def test_bad_request_falls_back_to_text(self):
        adapter = _make_adapter()
        adapter._bot.do_api_request = AsyncMock(side_effect=BadRequest("checklist invalid"))

        assert await maybe_send_checklist(adapter, "4242", TASK_LIST, None, None) is None

    @pytest.mark.asyncio
    async def test_transient_failure_is_uncertain_and_not_retried(self):
        adapter = _make_adapter()
        adapter._bot.do_api_request = AsyncMock(side_effect=RuntimeError("boom"))

        result = await maybe_send_checklist(adapter, "4242", TASK_LIST, None, None)

        assert result is not None and not result.success
        assert adapter._send_retry_is_final(result) is True

    @pytest.mark.asyncio
    async def test_missing_endpoint_falls_back(self):
        adapter = _make_adapter()
        adapter._bot.do_api_request = AsyncMock(side_effect=AttributeError("sendChecklist"))

        assert await maybe_send_checklist(adapter, "4242", TASK_LIST, None, None) is None


class TestAdapterIntegration:
    @pytest.mark.asyncio
    async def test_send_uses_the_native_checklist(self):
        adapter = _make_adapter()
        result = await adapter.send("4242", TASK_LIST)

        assert result.success
        adapter._bot.do_api_request.assert_awaited_once()
        adapter._bot.send_message.assert_not_called()

    @pytest.mark.asyncio
    async def test_send_falls_back_to_markdown_without_a_connection(self):
        adapter = _make_adapter(connection="")
        result = await adapter.send("4242", TASK_LIST)

        assert result.success
        adapter._bot.send_message.assert_awaited_once()
        adapter._bot.do_api_request.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_opt_out_leaves_ordinary_sends_untouched(self):
        adapter = _make_adapter({"checklist_emoji": ""})
        await adapter.send("4242", TASK_LIST)

        adapter._bot.do_api_request.assert_not_awaited()
        adapter._bot.send_message.assert_awaited_once()

    def test_business_connection_updates_are_tracked(self):
        adapter = _make_adapter()
        enabled = SimpleNamespace(business_connection=SimpleNamespace(id="bc-7", is_enabled=True))
        disabled = SimpleNamespace(business_connection=SimpleNamespace(id="bc-7", is_enabled=False))

        adapter._remember_business_connection(enabled)
        assert adapter._checklist_business_connection_id == "bc-7"

        adapter._remember_business_connection(disabled)
        assert adapter._checklist_business_connection_id == ""

    def test_disabled_update_keeps_other_connections(self):
        adapter = _make_adapter()
        adapter._checklist_business_connection_id = "bc-1"

        adapter._remember_business_connection(
            SimpleNamespace(business_connection=SimpleNamespace(id="bc-2", is_enabled=False)))

        assert adapter._checklist_business_connection_id == "bc-1"
