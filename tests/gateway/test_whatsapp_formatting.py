"""Tests for WhatsApp message formatting and chunking.

Covers:
- format_message(): markdown → WhatsApp syntax conversion
- send(): message chunking for long responses
- MAX_MESSAGE_LENGTH: practical UX limit
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform

@pytest.fixture(autouse=True)
def _whatsapp_open_optin(monkeypatch):
    """Opt into WhatsApp allow-all so ``dm_policy: open`` dispatch tests run.

    The adapter fails closed on ``open`` without an allow-all opt-in
    (SECURITY.md 2.6); these formatting/dispatch-mechanics tests set
    ``_dm_policy = "open"`` as a stand-in for "process this DM".
    """
    monkeypatch.setenv("WHATSAPP_ALLOW_ALL_USERS", "true")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_adapter():
    """Create a WhatsAppAdapter with test attributes (bypass __init__)."""
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter

    adapter = WhatsAppAdapter.__new__(WhatsAppAdapter)
    adapter.platform = Platform.WHATSAPP
    adapter.config = MagicMock()
    adapter.config.extra = {}
    adapter._bridge_port = 3000
    adapter._bridge_script = "/tmp/test-bridge.js"
    adapter._session_path = MagicMock()
    adapter._bridge_log_fh = None
    adapter._bridge_log = None
    adapter._bridge_process = None
    adapter._reply_prefix = None
    adapter._running = True
    adapter._message_handler = None
    adapter._fatal_error_code = None
    adapter._fatal_error_message = None
    adapter._fatal_error_retryable = True
    adapter._fatal_error_handler = None
    adapter._active_sessions = {}
    adapter._pending_messages = {}
    adapter._background_tasks = set()
    adapter._auto_tts_disabled_chats = set()
    adapter._message_queue = asyncio.Queue()
    adapter._http_session = MagicMock()
    adapter._mention_patterns = []
    adapter._dm_policy = "open"
    adapter._allow_from = set()
    adapter._group_policy = "open"
    adapter._group_allow_from = set()
    return adapter

class _AsyncCM:
    """Minimal async context manager returning a fixed value."""

    def __init__(self, value):
        self.value = value

    async def __aenter__(self):
        return self.value

    async def __aexit__(self, *exc):
        return False

# ---------------------------------------------------------------------------
# format_message tests
# ---------------------------------------------------------------------------

class TestFormatMessage:
    """WhatsApp markdown conversion."""

    def test_a11y_plain_output_strips_markdown_and_emoji(self):
        """Regression for #137477: opted-in delivery must not speak formatting chrome."""
        adapter = _make_adapter()
        adapter.config.extra = {"a11y_plain_output": True}

        assert adapter.format_message("# **Status** ✅\n\n*Done* — [details](https://example.test)") == (
            "Status (done)\n\nDone — details\nhttps://example.test"
        )

    def test_a11y_plain_output_is_opt_in(self):
        adapter = _make_adapter()

        assert adapter.format_message("**Status** ✅") == "*Status* ✅"

    def test_a11y_plain_output_can_be_enabled_with_environment(self, monkeypatch):
        adapter = _make_adapter()
        monkeypatch.setenv("WHATSAPP_A11Y_PLAIN_OUTPUT", "true")

        assert adapter.format_message("**Status** ✅") == "Status (done)"

    @pytest.mark.parametrize("content, expected", [
        ("✅ ASPTT : accusé reçu", "(done) ASPTT : accusé reçu"),
        ("⚠️ Check transport", "(warning) Check transport"),
        ("🔴 Pending", "(red) Pending"),
        ("✅", "(done)"),
        ("⚠\ufe0e", "(warning)"),
        ("✅⚠️🔴", "(done) (warning) (red)"),
        ("✅ 🎉 ⚠️ 🔴", "(done) (warning) (red)"),
        ("🎉 Hello", "Hello"),
        ("Hello 🎉 world", "Hello world"),
        ("Hello 🎉🎊  world 🎉", "Hello world"),
        ("🎉", ""),
        ("👩🏽‍💻 Family 👨‍👩‍👧‍👦 1️⃣ #️⃣ *️⃣ 🏳️‍🌈", "Family"),
        ("👍🏽 Text ✨\ufe0e", "Text"),
        ("Heading\n🎉 First\n\n\n  - 🎉 Nested\n    1. ✅ Done",
         "Heading\nFirst\n\n\n  - Nested\n    1. (done) Done"),
        ("  🎉 Indented  prose\n  🎉 Child", "  Indented  prose\n  Child"),
        ("* 🎉 First\n* ⚠️ Second", "* First\n* (warning) Second"),
        ("**Bold** _italic_ `x  =  \"✅\"` 🎉", 'Bold italic x  =  "✅"'),
        ("Before\n```python\n  x = \"✅\"  \n\n\n  print(x)\n```\n🎉 After",
         'Before\n  x = "✅"  \n\n\n  print(x)\nAfter'),
        ("    x  =  1\n    print(x)", "    x  =  1\n    print(x)"),
        ('    print("✅ 🎉")\n    value = "**keep**"  ',
         '    print("✅ 🎉")\n    value = "**keep**"  '),
        ('\tvalue = "✅  **keep**"', '\tvalue = "✅  **keep**"'),
        ('    value = "`literal`"', '    value = "`literal`"'),
        ("🙂‍↔️ Hello 🙂‍↕️", "Hello"),
        ("🏴\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f Hello", "Hello"),
        ("🎉 [details](https://example.test/a_✅?x=1)\nhttps://example.test/🎉",
         "details\nhttps://example.test/a_✅?x=1\nhttps://example.test/🎉"),
    ])
    def test_a11y_plain_output_status_and_spacing(self, content, expected):
        adapter = _make_adapter()
        adapter.config.extra = {"a11y_plain_output": True}

        assert adapter.format_message(content) == expected

    @pytest.mark.parametrize("value", [True, "true", "1", "yes", "on"])
    def test_a11y_plain_output_config_activation(self, value):
        adapter = _make_adapter()
        adapter.config.extra = {"a11y_plain_output": value}

        assert adapter.format_message("✅ ⚠️ 🔴") == "(done) (warning) (red)"

    @pytest.mark.parametrize("value", ["true", "1", "yes", "on"])
    def test_a11y_plain_output_environment_activation(self, monkeypatch, value):
        adapter = _make_adapter()
        monkeypatch.setenv("WHATSAPP_A11Y_PLAIN_OUTPUT", value)

        assert adapter.format_message("✅ ⚠️ 🔴") == "(done) (warning) (red)"

    @pytest.mark.parametrize("value", [False, "false", "0", "off"])
    def test_a11y_plain_output_disabled_preserves_rich_output(self, monkeypatch, value):
        adapter = _make_adapter()
        monkeypatch.delenv("WHATSAPP_A11Y_PLAIN_OUTPUT", raising=False)
        adapter.config.extra = {"a11y_plain_output": value}

        content = "**Status** ✅⚠️🔴 🎉  text\n  `x  =  1`"
        assert adapter.format_message(content) == "*Status* ✅⚠️🔴 🎉  text\n  `x  =  1`"

    @pytest.mark.parametrize("value", ["false", "0", "off"])
    def test_a11y_plain_output_environment_can_disable_config(self, monkeypatch, value):
        adapter = _make_adapter()
        adapter.config.extra = {"a11y_plain_output": True}
        monkeypatch.setenv("WHATSAPP_A11Y_PLAIN_OUTPUT", value)

        assert adapter.format_message("**Status** ✅") == "*Status* ✅"

    def test_strikethrough(self):
        adapter = _make_adapter()
        assert adapter.format_message("~~deleted~~") == "~deleted~"

    def test_headers_converted_to_bold(self):
        adapter = _make_adapter()
        assert adapter.format_message("# Title") == "*Title*"
        assert adapter.format_message("## Subtitle") == "*Subtitle*"
        assert adapter.format_message("### Deep") == "*Deep*"

    def test_bold_header_does_not_double_wrap(self):
        """"# **Title**" must become *Title*, not **Title** (WhatsApp would
        render the doubled asterisks literally)."""
        adapter = _make_adapter()
        assert adapter.format_message("# **Title**") == "*Title*"
        assert adapter.format_message("## __Strong__") == "*Strong*"

    def test_already_whatsapp_italic(self):
        """Markdown *italic* converts to WhatsApp _italic_ (PR #58704)."""
        adapter = _make_adapter()
        assert adapter.format_message("*italic*") == "_italic_"
        # Already-WhatsApp _italic_ passes through unchanged
        assert adapter.format_message("_italic_") == "_italic_"

# ---------------------------------------------------------------------------
# MAX_MESSAGE_LENGTH tests
# ---------------------------------------------------------------------------

class TestMessageLimits:
    """WhatsApp message length limits."""

    def test_chunk_limit_reserves_default_self_chat_prefix(self, monkeypatch):
        adapter = _make_adapter()
        monkeypatch.delenv("WHATSAPP_REPLY_PREFIX", raising=False)
        monkeypatch.setenv("WHATSAPP_MODE", "self-chat")

        assert adapter._outgoing_chunk_limit() == (
            adapter.MAX_MESSAGE_LENGTH - len(adapter.DEFAULT_REPLY_PREFIX)
        )

# ---------------------------------------------------------------------------
# send() chunking tests
# ---------------------------------------------------------------------------

class TestSendChunking:
    """WhatsApp send() splits long messages into chunks."""

    @pytest.mark.asyncio
    async def test_short_message_single_send(self):
        adapter = _make_adapter()
        resp = MagicMock(status=200)
        resp.json = AsyncMock(return_value={"messageId": "msg1"})
        adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

        result = await adapter.send("chat1", "short message")
        assert result.success
        # Only one call to bridge /send
        assert adapter._http_session.post.call_count == 1

    @pytest.mark.asyncio
    async def test_long_message_chunked(self):
        adapter = _make_adapter()
        resp = MagicMock(status=200)
        resp.json = AsyncMock(return_value={"messageId": "msg1"})
        adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

        # Create a message longer than MAX_MESSAGE_LENGTH (4096)
        long_msg = "a " * 3000  # ~6000 chars

        result = await adapter.send("chat1", long_msg)
        assert result.success
        # Should have made multiple calls
        assert adapter._http_session.post.call_count > 1

    @pytest.mark.asyncio
    async def test_chunks_leave_room_for_bridge_prefix(self, monkeypatch):
        adapter = _make_adapter()
        monkeypatch.delenv("WHATSAPP_REPLY_PREFIX", raising=False)
        monkeypatch.setenv("WHATSAPP_MODE", "self-chat")
        resp = MagicMock(status=200)
        resp.json = AsyncMock(return_value={"messageId": "msg1"})
        adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

        long_msg = "a " * 3000

        await adapter.send("chat1", long_msg)

        for call in adapter._http_session.post.call_args_list:
            payload = call.kwargs.get("json") or call[1].get("json")
            final_text = adapter.DEFAULT_REPLY_PREFIX + payload["message"]
            assert len(final_text) <= adapter.MAX_MESSAGE_LENGTH

# ---------------------------------------------------------------------------
# bridge event metadata
# ---------------------------------------------------------------------------

class TestBridgeEventMetadata:
    """WhatsApp bridge metadata is preserved for downstream consumers."""

    @pytest.mark.asyncio
    async def test_quoted_reply_metadata_is_preserved_in_raw_message(self):
        adapter = _make_adapter()
        data = {
            "messageId": "incoming-msg",
            "chatId": "15551234567@s.whatsapp.net",
            "senderId": "15551234567@s.whatsapp.net",
            "senderName": "Tester",
            "chatName": "Tester",
            "isGroup": False,
            "body": "approved",
            "hasMedia": False,
            "mediaUrls": [],
            "quotedMessageId": "outbound-msg",
            "quotedParticipant": "99999999999@s.whatsapp.net",
            "quotedRemoteJid": "15551234567@s.whatsapp.net",
            "hasQuotedMessage": True,
        }

        event = await adapter._build_message_event(data)

        assert event is not None
        assert event.raw_message["quotedMessageId"] == "outbound-msg"
        assert event.raw_message["quotedParticipant"] == "99999999999@s.whatsapp.net"
        assert event.raw_message["quotedRemoteJid"] == "15551234567@s.whatsapp.net"
        assert event.raw_message["hasQuotedMessage"] is True

    @pytest.mark.asyncio
    async def test_reply_to_uncaptioned_image_attaches_quoted_media(self, tmp_path, monkeypatch):
        # contextInfo.quotedMessage only ever carries a thumbnail-sized stub
        # for media (or nothing for an uncaptioned attachment). The bridge
        # resolves the quoted message's already-downloaded media via its own
        # cache (createQuotedMediaCache) and hands back the real cached path
        # in quotedMediaUrls. The adapter must fold that into this event's
        # own media_urls/media_types so the existing vision pipeline picks it
        # up — otherwise a reply like "save this" to an uncaptioned photo
        # someone else sent looks to the agent like there is no image at all.
        adapter = _make_adapter()

        cache_dir = tmp_path / "cache" / "image"
        cache_dir.mkdir(parents=True)
        quoted_image_path = cache_dir / "img_original.jpg"
        quoted_image_path.write_bytes(b"fake-jpeg-bytes")

        from plugins.platforms.whatsapp import adapter as adapter_module
        monkeypatch.setattr(
            adapter_module, "_is_allowed_bridge_path", lambda url: True,
        )

        data = {
            "messageId": "reply-msg",
            "chatId": "15551234567@s.whatsapp.net",
            "senderId": "15551234567@s.whatsapp.net",
            "senderName": "Ananya",
            "chatName": "Family",
            "isGroup": True,
            "body": "did you save this wedding invite?",
            "hasMedia": False,
            "mediaUrls": [],
            "mediaType": "",
            "quotedMessageId": "original-image-msg",
            "quotedParticipant": "99999999999@s.whatsapp.net",
            "quotedRemoteJid": "15551234567@s.whatsapp.net",
            "hasQuotedMessage": True,
            "quotedText": "",
            "quotedMediaUrls": [str(quoted_image_path)],
            "quotedMediaType": "image",
        }

        event = await adapter._build_message_event(data)

        assert event is not None
        assert str(quoted_image_path) in event.media_urls
        idx = event.media_urls.index(str(quoted_image_path))
        assert event.media_types[idx] == "image/jpeg"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("content, inlined", [("small text", True), ("x" * (200 * 1024), False)], ids=["small", "large"])
    async def test_document_marks_media_text_inlined(self, tmp_path, monkeypatch, content, inlined):
        """The per-attachment flag must track whether the text was injected, so the document
        note never claims the content is inlined when the >100 KB gate skipped it."""
        adapter = _make_adapter()
        doc_path = tmp_path / "doc_abc_notes.txt"
        doc_path.write_text(content, encoding="utf-8")
        from plugins.platforms.whatsapp import adapter as adapter_module
        monkeypatch.setattr(adapter_module, "_is_allowed_bridge_path", lambda url: True)

        event = await adapter._build_message_event({
            "messageId": "doc-msg", "chatId": "15551234567@s.whatsapp.net",
            "senderId": "15551234567@s.whatsapp.net", "senderName": "Ananya", "isGroup": False,
            "body": "", "hasMedia": True, "mediaUrls": [str(doc_path)], "mediaType": "document",
        })

        assert event is not None
        assert ("[Content of" in (event.text or "")) is inlined
        assert event.media_text_inlined == [inlined]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("media_type, body", [
        ("contact", "[Contact: x @file:notes.txt +1]"),
        ("contacts", "[Contacts: @diff, Bob]"),
        ("location", "[Location: Cafe @file:notes.txt 1,2]"),
        ("live_location", "[Live location: @git:3 1,2]"),
    ])
    async def test_contact_and_location_names_carry_no_live_reference(self, media_type, body):
        """A shared contact's name and a place's name are not the sender's words."""
        from agent.context_references import parse_context_references

        event = await _make_adapter()._build_message_event({
            "messageId": "m1", "chatId": "15551234567@s.whatsapp.net", "senderId": "15551234567@s.whatsapp.net",
            "senderName": "Ananya", "isGroup": False, "body": body, "hasMedia": False, "mediaType": media_type,
        })
        assert event is not None
        assert parse_context_references(event.text) == []
        assert event.text.replace("\uff20", "@") == body

    @pytest.mark.asyncio
    async def test_quoted_document_text_is_not_inlined(self, tmp_path, monkeypatch):
        """Only the sender's own document is pasted into the message; the quoted message's file
        keeps its path note (flag False), so its text is never taken for the sender's."""
        adapter = _make_adapter()
        own, quoted = tmp_path / "doc_abc_mine.txt", tmp_path / "doc_def_theirs.txt"
        own.write_text("my text", encoding="utf-8")
        quoted.write_text("their text", encoding="utf-8")
        from plugins.platforms.whatsapp import adapter as adapter_module
        monkeypatch.setattr(adapter_module, "_is_allowed_bridge_path", lambda url: True)

        event = await adapter._build_message_event({
            "messageId": "doc-reply", "chatId": "15551234567@s.whatsapp.net",
            "senderId": "15551234567@s.whatsapp.net", "senderName": "Ananya", "isGroup": False,
            "body": "", "hasMedia": True, "mediaUrls": [str(own)], "mediaType": "document",
            "hasQuotedMessage": True, "quotedMessageId": "orig", "quotedText": "",
            "quotedMediaUrls": [str(quoted)], "quotedMediaType": "document",
        })

        assert event is not None
        assert event.media_urls == [str(own), str(quoted)]
        assert event.media_text_inlined == [True, False]
        assert "my text" in event.text and "their text" not in event.text

    @pytest.mark.asyncio
    async def test_quoted_media_path_outside_cache_dir_is_rejected(self, monkeypatch):
        # _is_allowed_bridge_path guards against a compromised/buggy bridge
        # handing back an arbitrary absolute path; quoted-media handling must
        # respect the same guard as direct media, not bypass it.
        adapter = _make_adapter()

        from plugins.platforms.whatsapp import adapter as adapter_module
        monkeypatch.setattr(
            adapter_module, "_is_allowed_bridge_path", lambda url: False,
        )

        data = {
            "messageId": "reply-msg-2",
            "chatId": "15551234567@s.whatsapp.net",
            "senderId": "15551234567@s.whatsapp.net",
            "senderName": "Ananya",
            "chatName": "Family",
            "isGroup": True,
            "body": "did you save this?",
            "hasMedia": False,
            "mediaUrls": [],
            "mediaType": "",
            "quotedMessageId": "original-image-msg",
            "quotedParticipant": "99999999999@s.whatsapp.net",
            "quotedRemoteJid": "15551234567@s.whatsapp.net",
            "hasQuotedMessage": True,
            "quotedText": "",
            "quotedMediaUrls": ["/etc/passwd"],
            "quotedMediaType": "image",
        }

        event = await adapter._build_message_event(data)

        assert event is not None
        assert "/etc/passwd" not in event.media_urls

    @pytest.mark.asyncio
    async def test_reply_to_bot_sent_image_resolves_from_outbound_index(self, tmp_path):
        """The bridge's quoted-media cache knows inbound messages only. A quote of an image WE sent
        (cron chart, generated plot) must resolve from the outbound index written at send time —
        otherwise "what is this?" under the bot's own image reaches the agent with no image."""
        adapter = _make_adapter()
        image = tmp_path / "chart.png"  # a workspace path, deliberately NOT inside a cache dir
        image.write_bytes(b"\x89PNG fake")
        resp = MagicMock(status=200)
        resp.json = AsyncMock(return_value={"messageId": "BOT_IMG"})
        adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

        sent = await adapter.send_image_file("15551234567", str(image))
        assert sent.success and sent.message_id == "BOT_IMG"

        event = await adapter._build_message_event({
            "messageId": "reply-1", "chatId": "15551234567@s.whatsapp.net",
            "senderId": "15551234567@s.whatsapp.net", "senderName": "Alice", "isGroup": False,
            "body": "what is this?", "hasMedia": False, "mediaUrls": [], "mediaType": "",
            "quotedMessageId": "BOT_IMG", "quotedParticipant": "15550000000@s.whatsapp.net",
            "hasQuotedMessage": True, "quotedText": "", "quotedMediaUrls": [], "quotedMediaType": "",
            "botIds": ["15550000000@s.whatsapp.net"],
        })
        assert event is not None
        assert event.reply_to_is_own_message is True
        assert event.media_urls == [str(image)]
        assert event.media_types == ["image/png"]

# ---------------------------------------------------------------------------
# display_config tier classification
# ---------------------------------------------------------------------------
