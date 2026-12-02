"""Configured agent-message prefixes must be dropped before gateway dispatch."""
import unittest
from unittest.mock import AsyncMock

from gateway.config import PlatformConfig
from plugins.platforms.whatsapp.adapter import WhatsAppAdapter


class InboundPrefixFilterTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_notice_never_reaches_event_builder(self):
        adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={
            "ignored_message_prefixes": "hermes2:,hermes3:",
        }))
        adapter._build_message_event = AsyncMock(return_value=None)
        await adapter._process_inbound({"body": "hermes2:·"})
        adapter._build_message_event.assert_not_awaited()

    async def test_human_reply_quoting_agent_is_preserved(self):
        adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={
            "ignored_message_prefixes": "hermes2:,hermes3:",
        }))
        adapter._build_message_event = AsyncMock(return_value=None)
        message = {"body": "yes patch it", "quotedText": "hermes2:·"}
        await adapter._process_inbound(message)
        adapter._build_message_event.assert_awaited_once_with(message)

    async def test_disabled_filter_preserves_messages(self):
        adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={}))
        adapter._build_message_event = AsyncMock(return_value=None)
        message = {"body": "hermes2: help"}
        await adapter._process_inbound(message)
        adapter._build_message_event.assert_awaited_once_with(message)

    async def test_case_whitespace_and_list_prefixes(self):
        adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={
            "ignored_message_prefixes": ["hermes2:", "hermes3:", ""],
        }))
        adapter._build_message_event = AsyncMock(return_value=None)
        await adapter._process_inbound({"body": "  HERMES3: notice"})
        adapter._build_message_event.assert_not_awaited()
