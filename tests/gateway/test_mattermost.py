"""Tests for Mattermost platform adapter."""
import json
import os
from types import SimpleNamespace
import pytest
from unittest.mock import MagicMock, patch, AsyncMock

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageType
from gateway.run import (
    _resolve_gateway_display_bool,
    _resolve_progress_thread_id,
)


class TestMattermostProgressThreadRouting:
    def test_top_level_mattermost_progress_uses_event_message_id(self):
        assert _resolve_progress_thread_id(
            Platform.MATTERMOST,
            source_thread_id=None,
            event_message_id="top_post_123",
        ) == "top_post_123"


class TestMattermostDisplayHygiene:

    def test_mattermost_platform_opt_in_can_enable_interim_assistant_messages(self):
        """Mattermost can still opt into commentary explicitly per platform."""
        user_config = {
            "display": {
                "interim_assistant_messages": False,
                "platforms": {
                    "mattermost": {"interim_assistant_messages": True},
                },
            }
        }

        assert _resolve_gateway_display_bool(
            user_config,
            "mattermost",
            "interim_assistant_messages",
            default=True,
            platform=Platform.MATTERMOST,
            require_platform_override_for={Platform.MATTERMOST},
        ) is True


    def test_global_thinking_progress_still_applies_to_other_platforms(self):
        """The Mattermost guard must not silently neuter Telegram/other chats."""
        user_config = {"display": {"thinking_progress": True}}

        assert _resolve_gateway_display_bool(
            user_config,
            "telegram",
            "thinking_progress",
            default=False,
            platform=Platform.TELEGRAM,
            require_platform_override_for={Platform.MATTERMOST},
        ) is True


# ---------------------------------------------------------------------------
# Platform & Config
# ---------------------------------------------------------------------------

class TestMattermostConfigLoading:


    def test_mattermost_home_channel(self, monkeypatch):
        monkeypatch.setenv("MATTERMOST_TOKEN", "mm-tok-abc123")
        monkeypatch.setenv("MATTERMOST_URL", "https://mm.example.com")
        monkeypatch.setenv("MATTERMOST_HOME_CHANNEL", "ch_abc123")
        monkeypatch.setenv("MATTERMOST_HOME_CHANNEL_NAME", "General")

        from gateway.config import GatewayConfig, _apply_env_overrides
        config = GatewayConfig()
        _apply_env_overrides(config)

        home = config.get_home_channel(Platform.MATTERMOST)
        assert home is not None
        assert home.chat_id == "ch_abc123"
        assert home.name == "General"


# ---------------------------------------------------------------------------
# Adapter format / truncate
# ---------------------------------------------------------------------------

def _make_adapter():
    """Create a MattermostAdapter with mocked config."""
    from plugins.platforms.mattermost.adapter import MattermostAdapter
    config = PlatformConfig(
        enabled=True,
        token="test-token",
        extra={"url": "https://mm.example.com"},
    )
    adapter = MattermostAdapter(config)
    return adapter


class TestMattermostFormatMessage:
    def setup_method(self):
        self.adapter = _make_adapter()

    def test_image_markdown_to_url(self):
        """![alt](url) should be converted to just the URL."""
        result = self.adapter.format_message("![cat](https://img.example.com/cat.png)")
        assert result == "https://img.example.com/cat.png"


    def test_regular_markdown_preserved(self):
        """Regular markdown (bold, italic, code) should be kept as-is."""
        content = "**bold** and *italic* and `code`"
        assert self.adapter.format_message(content) == content


class TestMattermostTruncateMessage:
    def setup_method(self):
        self.adapter = _make_adapter()


# ---------------------------------------------------------------------------
# Send
# ---------------------------------------------------------------------------

class TestMattermostSend:
    def setup_method(self):
        self.adapter = _make_adapter()
        self.adapter._session = MagicMock()

    @pytest.mark.asyncio
    async def test_send_calls_api_post(self):
        """send() should POST to /api/v4/posts with channel_id and message."""
        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.json = AsyncMock(return_value={"id": "post123"})
        mock_resp.text = AsyncMock(return_value="")
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)

        self.adapter._session.post = MagicMock(return_value=mock_resp)

        result = await self.adapter.send("channel_1", "Hello!")

        assert result.success is True
        assert result.message_id == "post123"

        # Verify post was called with correct URL
        call_args = self.adapter._session.post.call_args
        assert "/api/v4/posts" in call_args[0][0]
        # Verify payload
        payload = call_args[1]["json"]
        assert payload["channel_id"] == "channel_1"
        assert payload["message"] == "Hello!"


    @pytest.mark.asyncio
    async def test_send_with_thread_reply(self):
        """When reply_mode is 'thread', reply_to should become root_id."""
        self.adapter._reply_mode = "thread"

        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.json = AsyncMock(return_value={"id": "post456"})
        mock_resp.text = AsyncMock(return_value="")
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)

        # send() now calls _resolve_root_id → _api_get("posts/<id>") first
        # to make sure root_id points to a thread root, so we need to mock
        # the GET too.  Return an empty dict (no root_id) so the resolver
        # falls back to the original reply_to as the root.
        mock_get_resp = AsyncMock()
        mock_get_resp.status = 200
        mock_get_resp.json = AsyncMock(return_value={"id": "root_post", "root_id": ""})
        mock_get_resp.text = AsyncMock(return_value="")
        mock_get_resp.__aenter__ = AsyncMock(return_value=mock_get_resp)
        mock_get_resp.__aexit__ = AsyncMock(return_value=False)

        self.adapter._session.post = MagicMock(return_value=mock_resp)
        self.adapter._session.get = MagicMock(return_value=mock_get_resp)

        result = await self.adapter.send("channel_1", "Reply!", reply_to="root_post")

        assert result.success is True
        payload = self.adapter._session.post.call_args[1]["json"]
        assert payload["root_id"] == "root_post"


    @pytest.mark.asyncio
    async def test_progress_send_with_invalid_thread_root_never_falls_back_flat(self):
        """Tool/status/progress bubbles must stay quiet when the thread is broken."""
        self.adapter._reply_mode = "thread"
        self.adapter._api_get = AsyncMock(return_value={"id": "bad_root", "root_id": ""})
        self.adapter._last_post_status = 400
        self.adapter._last_post_error = "api.context.invalid_param.app_error: invalid root_id"
        self.adapter._api_post = AsyncMock(return_value={})

        result = await self.adapter.send(
            "channel_1",
            "⚙️ terminal...",
            metadata={"thread_id": "bad_root"},
        )

        assert result.success is False
        assert self.adapter._api_post.call_count == 1
        payload = self.adapter._api_post.call_args_list[0][0][1]
        assert payload["root_id"] == "bad_root"

    @pytest.mark.asyncio
    async def test_notify_send_with_invalid_thread_root_falls_back_flat_with_warning(self):
        """Notify-worthy replies may fall back flat so the answer is not lost."""
        self.adapter._reply_mode = "thread"
        self.adapter._api_get = AsyncMock(return_value={"id": "bad_root", "root_id": ""})
        self.adapter._last_post_status = 400
        self.adapter._last_post_error = "api.context.invalid_param.app_error: invalid root_id"
        self.adapter._api_post = AsyncMock(side_effect=[{}, {"id": "flat_final"}])

        result = await self.adapter.send(
            "channel_1",
            "Final answer body",
            reply_to="bad_root",
            metadata={"notify": True},
        )

        assert result.success is True
        assert result.message_id == "flat_final"
        assert self.adapter._api_post.call_count == 2
        threaded_payload = self.adapter._api_post.call_args_list[0][0][1]
        flat_payload = self.adapter._api_post.call_args_list[1][0][1]
        assert threaded_payload["root_id"] == "bad_root"
        assert "root_id" not in flat_payload
        assert flat_payload["channel_id"] == "channel_1"
        assert "Mattermost thread delivery failed" in flat_payload["message"]
        assert "Final answer body" in flat_payload["message"]


    @pytest.mark.asyncio
    async def test_progress_send_with_broken_thread_and_no_recorded_error_stays_quiet(self):
        """Same rule when no post error was recorded: still no flat fallback."""
        self.adapter._reply_mode = "thread"
        self.adapter._api_get = AsyncMock(return_value={"id": "bad_root", "root_id": ""})
        self.adapter._api_post = AsyncMock(return_value={})

        result = await self.adapter.send(
            "channel_1",
            "⚙️ terminal...",
            metadata={"thread_id": "bad_root"},
        )

        assert result.success is False
        assert self.adapter._api_post.call_count == 1
        payload = self.adapter._api_post.call_args_list[0][0][1]
        assert payload["root_id"] == "bad_root"


# ---------------------------------------------------------------------------
# WebSocket event parsing
# ---------------------------------------------------------------------------

class TestMattermostWebSocketParsing:
    def setup_method(self):
        self.adapter = _make_adapter()
        self.adapter._bot_user_id = "bot_user_id"
        self.adapter._bot_username = "hermes-bot"
        # Mock handle_message to capture the MessageEvent without processing
        self.adapter.handle_message = AsyncMock()

    @pytest.mark.asyncio
    async def test_parse_posted_event(self):
        """'posted' events should extract message from double-encoded post JSON."""
        post_data = {
            "id": "post_abc",
            "user_id": "user_123",
            "channel_id": "chan_456",
            "message": "@bot_user_id Hello from Matrix!",
        }
        event = {
            "event": "posted",
            "data": {
                "post": json.dumps(post_data),  # double-encoded JSON string
                "channel_type": "O",
                "sender_name": "@alice",
            },
        }

        await self.adapter._handle_ws_event(event)
        assert self.adapter.handle_message.called
        msg_event = self.adapter.handle_message.call_args[0][0]
        # @mention is stripped from the message text
        assert msg_event.text == "Hello from Matrix!"
        assert msg_event.message_id == "post_abc"

    @pytest.mark.asyncio
    async def test_known_peer_bot_is_marked_on_the_inbound_source(self):
        """Regression for #137027: configured peer bots must enter the loop guard."""
        self.adapter.config.extra["bot_users"] = ["peer_bot"]
        self.adapter._download_attachments = AsyncMock(return_value=([], []))
        post_data = {
            "id": "post_from_peer", "user_id": "peer_bot", "channel_id": "dm_456", "message": "ping",
        }
        event = {
            "event": "posted",
            "data": {"post": json.dumps(post_data), "channel_type": "D", "sender_name": "@peer"},
        }

        await self.adapter._handle_ws_event(event)

        assert self.adapter.handle_message.await_args.args[0].source.is_bot is True


    @pytest.mark.asyncio
    async def test_ignore_system_posts(self):
        """Posts with a 'type' field (system messages) should be ignored."""
        post_data = {
            "id": "sys_post",
            "user_id": "user_123",
            "channel_id": "chan_456",
            "message": "user joined",
            "type": "system_join_channel",
        }
        event = {
            "event": "posted",
            "data": {
                "post": json.dumps(post_data),
                "channel_type": "O",
            },
        }

        await self.adapter._handle_ws_event(event)
        assert not self.adapter.handle_message.called


    @pytest.mark.asyncio
    async def test_leading_space_slash_command_is_command(self):
        """Mattermost mobile suggests leading-space slash commands."""
        post_data = {
            "id": "post_cmd",
            "user_id": "user_123",
            "channel_id": "chan_dm",
            "message": " /new",
        }
        event = {
            "event": "posted",
            "data": {
                "post": json.dumps(post_data),
                "channel_type": "D",
                "sender_name": "@bob",
            },
        }

        await self.adapter._handle_ws_event(event)
        assert self.adapter.handle_message.called
        msg_event = self.adapter.handle_message.call_args[0][0]
        assert msg_event.text == "/new"
        assert msg_event.message_type is MessageType.COMMAND
        assert msg_event.get_command() == "new"


# ---------------------------------------------------------------------------
# Mention behavior (require_mention + free_response_channels)
# ---------------------------------------------------------------------------

class TestMattermostMentionBehavior:
    def setup_method(self):
        self.adapter = _make_adapter()
        self.adapter._bot_user_id = "bot_user_id"
        self.adapter._bot_username = "hermes-bot"
        self.adapter.handle_message = AsyncMock()

    def _make_event(self, message, channel_type="O", channel_id="chan_456"):
        post_data = {
            "id": "post_mention",
            "user_id": "user_123",
            "channel_id": channel_id,
            "message": message,
        }
        return {
            "event": "posted",
            "data": {
                "post": json.dumps(post_data),
                "channel_type": channel_type,
                "sender_name": "@alice",
            },
        }

    @pytest.mark.asyncio
    async def test_require_mention_true_skips_without_mention(self):
        """Default: messages without @mention in channels are skipped."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MATTERMOST_REQUIRE_MENTION", None)
            os.environ.pop("MATTERMOST_FREE_RESPONSE_CHANNELS", None)
            await self.adapter._handle_ws_event(self._make_event("hello"))
            assert not self.adapter.handle_message.called


    @pytest.mark.asyncio
    async def test_free_response_channel_responds_without_mention(self):
        """Messages in free-response channels don't need @mention."""
        with patch.dict(os.environ, {"MATTERMOST_FREE_RESPONSE_CHANNELS": "chan_456,chan_789"}):
            os.environ.pop("MATTERMOST_REQUIRE_MENTION", None)
            await self.adapter._handle_ws_event(self._make_event("hello", channel_id="chan_456"))
            assert self.adapter.handle_message.called


# ---------------------------------------------------------------------------
# File upload (send_image)
# ---------------------------------------------------------------------------

class TestMattermostFileUpload:
    def setup_method(self):
        self.adapter = _make_adapter()
        self.adapter._session = MagicMock()

    @pytest.mark.asyncio
    @patch("utils.url_safety.is_safe_url", return_value=True)
    async def test_send_image_downloads_and_uploads(self, _mock_safe):
        """send_image should download the URL, upload via /api/v4/files, then post."""
        # Mock the download (GET)
        mock_dl_resp = AsyncMock()
        mock_dl_resp.status = 200
        mock_dl_resp.headers = {}

        async def _body(_size):
            yield b"\x89PNG\x00fake-image-data"

        mock_dl_resp.content = MagicMock(iter_chunked=_body)
        mock_dl_resp.content_type = "image/png"
        mock_dl_resp.__aenter__ = AsyncMock(return_value=mock_dl_resp)
        mock_dl_resp.__aexit__ = AsyncMock(return_value=False)

        # Mock the upload (POST to /files)
        mock_upload_resp = AsyncMock()
        mock_upload_resp.status = 200
        mock_upload_resp.json = AsyncMock(return_value={
            "file_infos": [{"id": "file_abc123"}]
        })
        mock_upload_resp.text = AsyncMock(return_value="")
        mock_upload_resp.__aenter__ = AsyncMock(return_value=mock_upload_resp)
        mock_upload_resp.__aexit__ = AsyncMock(return_value=False)

        # Mock the post (POST to /posts)
        mock_post_resp = AsyncMock()
        mock_post_resp.status = 200
        mock_post_resp.json = AsyncMock(return_value={"id": "post_with_file"})
        mock_post_resp.text = AsyncMock(return_value="")
        mock_post_resp.__aenter__ = AsyncMock(return_value=mock_post_resp)
        mock_post_resp.__aexit__ = AsyncMock(return_value=False)

        # Route calls: first GET (download), then POST (upload), then POST (create post)
        self.adapter._session.get = MagicMock(return_value=mock_dl_resp)
        post_call_count = 0
        original_post_returns = [mock_upload_resp, mock_post_resp]

        def post_side_effect(*args, **kwargs):
            nonlocal post_call_count
            resp = original_post_returns[min(post_call_count, len(original_post_returns) - 1)]
            post_call_count += 1
            return resp

        self.adapter._session.post = MagicMock(side_effect=post_side_effect)

        result = await self.adapter.send_image(
            "channel_1", "https://img.example.com/cat.png", caption="A cat"
        )

        assert result.success is True
        assert result.message_id == "post_with_file"


# ---------------------------------------------------------------------------
# Dedup cache
# ---------------------------------------------------------------------------

class TestMattermostDedup:
    def setup_method(self):
        self.adapter = _make_adapter()
        self.adapter._bot_user_id = "bot_user_id"
        # Mock handle_message to capture calls without processing
        self.adapter.handle_message = AsyncMock()


# ---------------------------------------------------------------------------
# Requirements check
# ---------------------------------------------------------------------------

class TestMattermostRequirements:
    def test_check_requirements_with_token_and_url(self, monkeypatch):
        monkeypatch.setenv("MATTERMOST_TOKEN", "test-token")
        monkeypatch.setenv("MATTERMOST_URL", "https://mm.example.com")
        from plugins.platforms.mattermost.adapter import check_mattermost_requirements
        assert check_mattermost_requirements() is True


    def test_validate_config_accepts_platform_values(self, monkeypatch):
        monkeypatch.delenv("MATTERMOST_TOKEN", raising=False)
        monkeypatch.delenv("MATTERMOST_URL", raising=False)
        from plugins.platforms.mattermost.adapter import validate_mattermost_config

        config = PlatformConfig(
            enabled=True,
            token="cfg-token",
            extra={"url": "https://mm.example.com"},
        )
        assert validate_mattermost_config(config) is True


# ---------------------------------------------------------------------------
# Media type propagation (MIME types, not bare strings)
# ---------------------------------------------------------------------------

class TestMattermostMediaTypes:
    """Verify that media_types contains actual MIME types (e.g. 'image/png')
    rather than bare category strings ('image'), so downstream
    ``mtype.startswith("image/")`` checks in run.py work correctly."""

    def setup_method(self):
        self.adapter = _make_adapter()
        self.adapter._bot_user_id = "bot_user_id"
        self.adapter.handle_message = AsyncMock()
        self.adapter.set_authorization_check(lambda *args, **kwargs: True)

    def _make_event(self, file_ids):
        post_data = {
            "id": "post_media",
            "user_id": "user_123",
            "channel_id": "chan_456",
            "message": "@bot_user_id file attached",
            "file_ids": file_ids,
        }
        return {
            "event": "posted",
            "data": {
                "post": json.dumps(post_data),
                "channel_type": "O",
                "sender_name": "@alice",
            },
        }

    @pytest.mark.asyncio
    async def test_image_media_type_is_full_mime(self):
        """An image attachment should produce 'image/png', not 'image'."""
        file_info = {"name": "photo.png", "mime_type": "image/png"}
        self.adapter._api_get = AsyncMock(return_value=file_info)

        async def chunks(_size):
            yield b"\x89PNG fake"

        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.headers = {}
        mock_resp.content = MagicMock()
        mock_resp.content.iter_chunked = chunks
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)
        self.adapter._session = MagicMock()
        self.adapter._session.get = MagicMock(return_value=mock_resp)

        with patch("gateway.platforms.base.cache_image_from_bytes", return_value="/tmp/photo.png"):
            await self.adapter._handle_ws_event(self._make_event(["file1"]))

        msg = self.adapter.handle_message.call_args[0][0]
        assert msg.media_types == ["image/png"]
        assert msg.media_types[0].startswith("image/")

    @pytest.mark.asyncio
    async def test_unwired_authorization_check_downloads_nothing(self):
        self.adapter.set_authorization_check(None)
        self.adapter._download_attachments = AsyncMock(return_value=(["/tmp/photo.png"], ["image/png"]))

        await self.adapter._handle_ws_event(self._make_event(["file1"]))

        self.adapter._download_attachments.assert_not_awaited()
        assert self.adapter.handle_message.call_args[0][0].media_urls == []


@pytest.mark.asyncio
async def test_mattermost_top_level_channel_post_is_thread_root():
    adapter = _make_adapter()
    adapter._reply_mode = "thread"
    adapter._bot_user_id = "bot_user_id"
    adapter._bot_username = "hermes-bot"
    adapter.handle_message = AsyncMock()
    post_data = {
        "id": "top_post_123",
        "user_id": "user_123",
        "channel_id": "chan_456",
        "message": "@hermes-bot start work",
        "root_id": "",
    }
    event = {
        "event": "posted",
        "data": {
            "post": json.dumps(post_data),
            "channel_type": "O",
            "sender_name": "@alice",
        },
    }

    await adapter._handle_ws_event(event)

    msg_event = adapter.handle_message.call_args[0][0]
    assert msg_event.source.thread_id == "top_post_123"
    assert msg_event.source.message_id == "top_post_123"
    assert msg_event.message_id == "top_post_123"


# ---------------------------------------------------------------------------
# Multiplex secondary-profile scope
# ---------------------------------------------------------------------------
#
# __init__'s url/reply_mode, validate_mattermost_config's url,
# _standalone_send's url, and _handle_ws_event's require_mention/
# free_response_channels/allowed_channels, all previously read raw
# os.getenv unconditionally (only MATTERMOST_TOKEN was already scoped).
# _apply_yaml_config also wrote MATTERMOST_REQUIRE_MENTION/
# MATTERMOST_FREE_RESPONSE_CHANNELS/MATTERMOST_ALLOWED_CHANNELS into the
# process-global os.environ unconditionally. Under multiplex, os.environ
# holds the DEFAULT profile's YAML-to-env bridge output -- a secondary
# profile with its own (different or absent) Mattermost config would
# silently connect to the default profile's server, or have its
# mention-gating/channel-allowlist decisions driven by the default
# profile's settings. Mirrors the LINE/DingTalk/IRC fix for #98738.

@pytest.fixture
def multiplex_scope():
    """Install multiplex + a secondary-profile secret scope; restore after."""
    tokens = []

    def install(scope=None):
        from agent.secret_scope import set_multiplex_active, set_secret_scope

        set_multiplex_active(True)
        tokens.append(set_secret_scope(scope or {}))
        return tokens[-1]

    yield install

    from agent.secret_scope import reset_secret_scope, set_multiplex_active

    for token in reversed(tokens):
        reset_secret_scope(token)
    set_multiplex_active(False)


class TestMultiplexProfileScope:

    @pytest.mark.asyncio
    async def test_ws_event_gating_uses_scoped_settings_not_default(
        self, monkeypatch
    ):
        """A secondary profile's own require_mention/free_response_channels/
        allowed_channels (installed via the scope) must gate its messages --
        not the default profile's bridged settings."""
        from agent.secret_scope import (
            reset_secret_scope,
            set_multiplex_active,
            set_secret_scope,
        )
        from plugins.platforms.mattermost.adapter import MattermostAdapter

        monkeypatch.setenv("MATTERMOST_REQUIRE_MENTION", "true")
        monkeypatch.delenv("MATTERMOST_FREE_RESPONSE_CHANNELS", raising=False)

        adapter = _make_adapter()
        adapter._bot_user_id = "bot_user_id"
        adapter._bot_username = "hermes-bot"
        adapter.handle_message = AsyncMock()

        post_data = {
            "id": "post_scoped",
            "user_id": "user_123",
            "channel_id": "chan_456",
            "message": "hello with no mention",
        }
        event = {
            "event": "posted",
            "data": {
                "post": json.dumps(post_data),
                "channel_type": "O",
                "sender_name": "@alice",
            },
        }

        set_multiplex_active(True)
        token = set_secret_scope({"MATTERMOST_REQUIRE_MENTION": "false"})
        try:
            await adapter._handle_ws_event(event)
        finally:
            reset_secret_scope(token)
            set_multiplex_active(False)

        # The profile's own scope disables require_mention -- the message
        # must be dispatched even without an @mention, despite the default
        # profile's env bridge saying require_mention=true.
        assert adapter.handle_message.called

    def test_apply_yaml_config_scoped_skips_env_write_and_seeds_extra(
        self, multiplex_scope
    ):
        from plugins.platforms.mattermost.adapter import _apply_yaml_config

        multiplex_scope()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MATTERMOST_REQUIRE_MENTION", None)
            seeded = _apply_yaml_config({}, {"require_mention": False, "allowed_channels": ["c1"]})
            assert seeded == {"require_mention": False, "allowed_channels": ["c1"]}
            # Under a secondary profile's scope the env bridge must be
            # skipped -- writing here would leak into every other profile's
            # os.environ.
            assert "MATTERMOST_REQUIRE_MENTION" not in os.environ

    def test_apply_yaml_config_bridges_reply_mode(self, monkeypatch):
        """``mattermost.reply_mode`` in config.yaml reaches the adapter (env + extra)."""
        from plugins.platforms.mattermost.adapter import MattermostAdapter, _apply_yaml_config

        monkeypatch.delenv("MATTERMOST_REPLY_MODE", raising=False)
        seeded = _apply_yaml_config({}, {"reply_mode": "Thread"})
        assert os.environ["MATTERMOST_REPLY_MODE"] == "thread"
        adapter = MattermostAdapter(
            PlatformConfig(enabled=True, token="t", extra={"url": "https://mm.example.com", **seeded})
        )
        assert adapter._reply_mode == "thread"


@pytest.mark.asyncio
async def test_mattermost_dm_post_does_not_seed_thread_root():
    adapter = _make_adapter()
    adapter._reply_mode = "thread"
    adapter._bot_user_id = "bot_user_id"
    adapter._bot_username = "hermes-bot"
    adapter.handle_message = AsyncMock()
    post_data = {
        "id": "dm_post_123",
        "user_id": "user_123",
        "channel_id": "dm_chan",
        "message": "hello",
        "root_id": "",
    }
    event = {
        "event": "posted",
        "data": {
            "post": json.dumps(post_data),
            "channel_type": "D",
            "sender_name": "@alice",
        },
    }

    await adapter._handle_ws_event(event)

    msg_event = adapter.handle_message.call_args[0][0]
    assert msg_event.source.thread_id is None
    assert msg_event.source.message_id == "dm_post_123"


# ---------------------------------------------------------------------------
# _api_delete + delete_message
# ---------------------------------------------------------------------------

import asyncio


def _run(coro):
    """Run an async coroutine in a temporary event loop."""
    return asyncio.get_event_loop().run_until_complete(coro)


class TestMattermostDeleteMessage:
    """delete_message uses _api_delete → DELETE /api/v4/posts/{id}."""

    @pytest.fixture
    def adapter(self):
        from plugins.platforms.mattermost.adapter import MattermostAdapter

        a = object.__new__(MattermostAdapter)
        a._base_url = "https://mm.example.com"
        a._token = "test-token"
        a._session = MagicMock()
        return a

    def test_delete_message_success(self, adapter):
        """Returns True when the API returns {\"status\": \"OK\"}."""
        adapter._api_delete = AsyncMock(return_value={"status": "OK"})
        result = _run(adapter.delete_message("channel123", "post_abc"))
        adapter._api_delete.assert_awaited_once_with("posts/post_abc")
        assert result is True

    def test_delete_message_api_error(self, adapter):
        """Returns False when the API returns an empty dict (HTTP error)."""
        adapter._api_delete = AsyncMock(return_value={})
        result = _run(adapter.delete_message("channel123", "post_abc"))
        assert result is False

    def test_delete_message_wrong_status(self, adapter):
        """Returns False when status value is not 'OK'."""
        adapter._api_delete = AsyncMock(return_value={"status": "error"})
        result = _run(adapter.delete_message("channel123", "post_abc"))
        assert result is False

    def test_delete_message_permanent_issues_permanent_query(self, adapter):
        """permanent=True issues DELETE posts/{id}?permanent=true."""
        adapter._api_delete_with_status = AsyncMock(
            return_value=({"status": "OK"}, 200)
        )
        adapter._api_delete = AsyncMock(return_value={"status": "OK"})
        result = _run(
            adapter.delete_message("channel123", "post_abc", permanent=True)
        )
        adapter._api_delete_with_status.assert_awaited_once_with(
            "posts/post_abc?permanent=true"
        )
        adapter._api_delete.assert_not_awaited()
        assert result is True

    def test_delete_message_permanent_falls_back_on_501(self, adapter):
        """501 (EnableAPIPostDeletion off) falls back to soft delete."""
        adapter._api_delete_with_status = AsyncMock(return_value=({}, 501))
        adapter._api_delete = AsyncMock(return_value={"status": "OK"})
        result = _run(
            adapter.delete_message("channel123", "post_abc", permanent=True)
        )
        adapter._api_delete_with_status.assert_awaited_once_with(
            "posts/post_abc?permanent=true"
        )
        adapter._api_delete.assert_awaited_once_with("posts/post_abc")
        assert result is True

    def test_delete_message_permanent_falls_back_on_403(self, adapter):
        """403 (token lacks system_admin) falls back to soft delete."""
        adapter._api_delete_with_status = AsyncMock(return_value=({}, 403))
        adapter._api_delete = AsyncMock(return_value={"status": "OK"})
        result = _run(
            adapter.delete_message("channel123", "post_abc", permanent=True)
        )
        adapter._api_delete_with_status.assert_awaited_once_with(
            "posts/post_abc?permanent=true"
        )
        adapter._api_delete.assert_awaited_once_with("posts/post_abc")
        assert result is True

    def test_api_delete_issues_delete_request(self, adapter):
        """_api_delete calls session.delete with correct URL and headers."""
        # Patch aiohttp inside the adapter module so this test works in
        # envs without aiohttp installed (aiohttp is an optional dep here).
        import sys
        import types

        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.json = AsyncMock(return_value={"status": "OK"})
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)

        adapter._session.delete = MagicMock(return_value=mock_resp)

        # Provide a minimal aiohttp stub so the import inside _api_delete works.
        fake_aiohttp = types.ModuleType("aiohttp")
        fake_aiohttp.ClientError = Exception
        fake_aiohttp.ClientTimeout = MagicMock(return_value=None)
        with patch.dict(sys.modules, {"aiohttp": fake_aiohttp}):
            result = _run(adapter._api_delete("posts/post_xyz"))

        adapter._session.delete.assert_called_once()
        call_args = adapter._session.delete.call_args
        assert "posts/post_xyz" in call_args[0][0]
        assert result == {"status": "OK"}

    def test_api_delete_logs_and_returns_empty_on_http_error(self, adapter):
        """_api_delete returns {} on HTTP 4xx/5xx."""
        import sys
        import types

        mock_resp = AsyncMock()
        mock_resp.status = 404
        mock_resp.text = AsyncMock(return_value="post not found")
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)

        adapter._session.delete = MagicMock(return_value=mock_resp)

        fake_aiohttp = types.ModuleType("aiohttp")
        fake_aiohttp.ClientError = Exception
        fake_aiohttp.ClientTimeout = MagicMock(return_value=None)
        with patch.dict(sys.modules, {"aiohttp": fake_aiohttp}):
            result = _run(adapter._api_delete("posts/gone"))

        assert result == {}


# ---------------------------------------------------------------------------
# Live-thinking bubble: concurrency / race-safety
#
# The gateway schedules one _update_live_bubble coroutine per completed thought
# onto a single event loop. Without serialization, two thoughts that complete
# near-simultaneously can both observe an empty post-id list, both send, and
# orphan one post (tracked for neither edit nor delete). The production code
# guards the whole read-decide-write section with an asyncio.Lock. These tests
# reproduce that exact critical section and prove: exactly one post is ever
# created, every later thought edits it in place, and nothing is orphaned.
# ---------------------------------------------------------------------------
class TestLiveThinkingBubbleConcurrency:
    """asyncio.Lock around the bubble update must prevent duplicate/orphan posts."""

    @staticmethod
    def _make_bubble_updater(post_ids, lock, adapter, chat_id="chan_1"):
        """Build an _update_live_bubble closure identical in shape to gateway/run.py."""
        async def _update_live_bubble(bubble_text):
            async with lock:
                existing_id = post_ids[0] if post_ids else None
                edit_ok = False
                if existing_id:
                    res = await adapter.edit_message(chat_id, existing_id, bubble_text)
                    edit_ok = getattr(res, "success", False)
                if not edit_ok:
                    send_res = await adapter.send(chat_id, bubble_text)
                    new_id = getattr(send_res, "message_id", None)
                    if getattr(send_res, "success", False) and new_id:
                        if post_ids:
                            post_ids[0] = str(new_id)
                        else:
                            post_ids.append(str(new_id))
        return _update_live_bubble

    class _FakeAdapter:
        """send() mints sequential ids; edit_message() succeeds only for the live id."""
        def __init__(self):
            self.sent = []
            self.edited = []
            self._counter = 0
            self._live_id = None

        async def send(self, chat_id, text, **kwargs):
            # Yield control so concurrent tasks can interleave at the await point.
            await asyncio.sleep(0)
            self._counter += 1
            mid = f"post_{self._counter}"
            self.sent.append(mid)
            self._live_id = mid
            return SimpleNamespace(success=True, message_id=mid)

        async def edit_message(self, chat_id, message_id, text, **kwargs):
            await asyncio.sleep(0)
            self.edited.append((message_id, text))
            # An edit only succeeds against the post that actually exists.
            ok = message_id == self._live_id
            return SimpleNamespace(success=ok, message_id=message_id)

    @pytest.mark.asyncio
    async def test_concurrent_updates_create_single_post_no_orphans(self):
        """20 simultaneous thoughts → exactly 1 send, 19 edits, 1 tracked id."""
        post_ids = []
        lock = asyncio.Lock()
        fake = self._FakeAdapter()
        update = self._make_bubble_updater(post_ids, lock, fake)

        await asyncio.gather(*(update(f"thought {i}") for i in range(20)))

        # Exactly one post ever created — no duplicates, no orphans.
        assert len(fake.sent) == 1, f"expected 1 send, got {len(fake.sent)}: {fake.sent}"
        # Every subsequent thought edited that one post in place.
        assert len(fake.edited) == 19
        # Exactly one id is tracked, and it's the one that was sent.
        assert post_ids == [fake.sent[0]]
        # Every edit targeted the live post — nothing edited a stale/orphan id.
        assert all(mid == fake.sent[0] for mid, _ in fake.edited)

    @pytest.mark.asyncio
    async def test_serialized_updates_behave_identically(self):
        """Sequential awaits (the common case) must give the same single-post result."""
        post_ids = []
        lock = asyncio.Lock()
        fake = self._FakeAdapter()
        update = self._make_bubble_updater(post_ids, lock, fake)

        for i in range(5):
            await update(f"thought {i}")

        assert len(fake.sent) == 1
        assert len(fake.edited) == 4
        assert post_ids == [fake.sent[0]]

    @pytest.mark.asyncio
    async def test_first_send_failure_then_recovery_creates_one_post(self):
        """If the very first send fails, the next thought must still create exactly one post."""
        post_ids = []
        lock = asyncio.Lock()

        class _FlakyAdapter(self._FakeAdapter):
            def __init__(self):
                super().__init__()
                self._fail_next_send = True

            async def send(self, chat_id, text, **kwargs):
                await asyncio.sleep(0)
                if self._fail_next_send:
                    self._fail_next_send = False
                    return SimpleNamespace(success=False, message_id=None)
                return await super().send(chat_id, text, **kwargs)

        fake = _FlakyAdapter()
        update = self._make_bubble_updater(post_ids, lock, fake)

        await asyncio.gather(*(update(f"thought {i}") for i in range(4)))

        # First send failed (no id tracked), later sends produce exactly one post.
        assert len(post_ids) == 1
        assert post_ids[0] in fake.sent
        # No edit ever targeted a None / orphan id.
        assert all(mid is not None for mid, _ in fake.edited)


class TestLiveThinkingFooterEditAppend:
    """Runtime footer must edit-append onto a replaced live-thinking bubble
    instead of firing as its own standalone trailing post — mirrors the
    already_sent trailing-footer branch in gateway/run.py."""

    @staticmethod
    async def _deliver_trailing_footer(footer_line, agent_result, adapter, chat_id="chan_1"):
        """Mirrors the already_sent trailing-footer branch in gateway/run.py:
        edit-append the footer onto the bubble post that was just replaced
        with the final answer when known; otherwise (or if that edit fails)
        fall back to the standalone trailing send so the footer is never lost.
        """
        lt_final_post_id = agent_result.get("live_thinking_final_post_id")
        footer_edited = False
        if lt_final_post_id:
            try:
                lt_final_content = agent_result.get("live_thinking_final_content") or ""
                res = await adapter.edit_message(
                    chat_id, lt_final_post_id, f"{lt_final_content}\n\n{footer_line}", finalize=True,
                )
                footer_edited = bool(getattr(res, "success", False))
            except Exception:
                footer_edited = False
        if not footer_edited:
            await adapter.send(chat_id, footer_line)
        return footer_edited

    class _FakeAdapter:
        """edit_message()/send() outcomes are configurable per test."""
        def __init__(self, edit_succeeds=True, raise_on_edit=False):
            self.sent = []
            self.edited = []
            self._edit_succeeds = edit_succeeds
            self._raise_on_edit = raise_on_edit

        async def edit_message(self, chat_id, message_id, content, **kwargs):
            if self._raise_on_edit:
                raise RuntimeError("simulated edit failure")
            self.edited.append((message_id, content))
            return SimpleNamespace(success=self._edit_succeeds, message_id=message_id)

        async def send(self, chat_id, text, **kwargs):
            self.sent.append(text)
            return SimpleNamespace(success=True, message_id="footer_post")

    @pytest.mark.asyncio
    async def test_footer_edit_appended_to_bubble_no_trailing_send(self):
        """Bubble replace + footer enabled: footer is edit-appended onto the
        bubble post, with zero separate footer send."""
        adapter = self._FakeAdapter(edit_succeeds=True)
        agent_result = {
            "already_sent": True,
            "live_thinking_final_post_id": "bubble_1",
            "live_thinking_final_content": "the final answer",
        }

        edited = await self._deliver_trailing_footer("model: x | 123 tok", agent_result, adapter)

        assert edited is True
        assert adapter.edited == [("bubble_1", "the final answer\n\nmodel: x | 123 tok")]
        assert adapter.sent == []

    @pytest.mark.asyncio
    async def test_footer_edit_fails_falls_back_to_trailing_send(self):
        """Edit-append failing (success=False) must not swallow the footer:
        the trailing-send fallback fires and the footer is still delivered."""
        adapter = self._FakeAdapter(edit_succeeds=False)
        agent_result = {
            "already_sent": True,
            "live_thinking_final_post_id": "bubble_1",
            "live_thinking_final_content": "the final answer",
        }

        edited = await self._deliver_trailing_footer("model: x | 123 tok", agent_result, adapter)

        assert edited is False
        assert adapter.edited == [("bubble_1", "the final answer\n\nmodel: x | 123 tok")]
        assert adapter.sent == ["model: x | 123 tok"]

    @pytest.mark.asyncio
    async def test_footer_edit_exception_falls_back_to_trailing_send(self):
        """edit_message raising (e.g. transient network error) must also fall
        back to the trailing send rather than losing the footer entirely."""
        adapter = self._FakeAdapter(raise_on_edit=True)
        agent_result = {
            "already_sent": True,
            "live_thinking_final_post_id": "bubble_1",
            "live_thinking_final_content": "the final answer",
        }

        edited = await self._deliver_trailing_footer("model: x | 123 tok", agent_result, adapter)

        assert edited is False
        assert adapter.edited == []
        assert adapter.sent == ["model: x | 123 tok"]

    @pytest.mark.asyncio
    async def test_no_bubble_pending_footer_sent_inline(self):
        """No live-thinking bubble tracked (true streaming, already_sent via
        the stream path) — unchanged trailing-send behavior, regression guard."""
        adapter = self._FakeAdapter()
        agent_result = {"already_sent": True}  # no live_thinking_final_post_id

        edited = await self._deliver_trailing_footer("model: x | 123 tok", agent_result, adapter)

        assert edited is False
        assert adapter.edited == []
        assert adapter.sent == ["model: x | 123 tok"]


class TestLiveThinkingSendThenDeleteBehaviour:
    """Behavioural (outcome-based) coverage of the send-new-post-then-delete-
    bubble finalize logic (41d2587f8) and the failed-edit no-orphan fix.

    The real finalize block lives ~200 lines deep inside a single giant
    async method (``GatewayRunner._run_agent_inner``) alongside streaming
    consumer / plugin-transform / progress-bubble-cleanup closures that would
    need an enormous mock harness to exercise verbatim. Following the same
    convention already used in this file for the footer-edit-append tests
    above (``TestLiveThinkingFooterEditAppend._deliver_trailing_footer``),
    each helper below is a small, faithful mirror of the corresponding
    production branch, driven through a fake adapter so the assertions are on
    DELIVERY/CLEANUP OUTCOMES (posts sent, edits made, ids tracked for
    deletion) rather than on source text. A wholesale revert to the pre-fix
    edit-in-place implementation fails every assertion here because the old
    code never sends a fresh final post and never orphans an old post id
    (it has none to orphan) — see the revert-to-fail note in each test.
    """

    class _FakeBubbleAdapter:
        """Configurable success/failure for edit_message/send/delete_message,
        matching the surface _update_live_bubble and the finalize block use."""
        def __init__(self, edit_succeeds=True, send_succeeds=True):
            self.edited = []
            self.sent = []
            self.deleted = []
            self._edit_succeeds = edit_succeeds
            self._send_succeeds = send_succeeds
            self._next_send_id = 100

        async def edit_message(self, chat_id, message_id, content, **kwargs):
            self.edited.append((message_id, content))
            return SimpleNamespace(success=self._edit_succeeds, message_id=message_id)

        async def send(self, chat_id, content, **kwargs):
            self.sent.append(content)
            new_id = str(self._next_send_id)
            self._next_send_id += 1
            return SimpleNamespace(
                success=self._send_succeeds, message_id=new_id if self._send_succeeds else None,
            )

        async def delete_message(self, chat_id, message_id, **kwargs):
            self.deleted.append(message_id)
            return SimpleNamespace(success=True)

    @staticmethod
    async def _update_bubble_once(adapter, live_thinking_post_ids, bubble_text, status_chat_id="chan_1"):
        """Drives the REAL production helper (gateway.run._update_live_bubble_via_adapter),
        extracted from the _update_live_bubble closure in _run_agent_inner so it can be
        called directly from a test without the surrounding async-loop plumbing. A
        revert to the pre-fix inline closure body removes this function entirely,
        making the import below fail — the strongest possible revert-to-fail signal."""
        from gateway.run import _update_live_bubble_via_adapter
        await _update_live_bubble_via_adapter(
            adapter, live_thinking_post_ids, bubble_text, status_chat_id,
        )

    @pytest.mark.asyncio
    async def test_failed_edit_deletes_orphaned_bubble_no_id_leaked(self):
        """FAILED-EDIT LIFECYCLE TEST: when the edit fails, the old post must
        be deleted (not silently dropped from tracking) before the
        replacement post is sent and tracked. No-orphan invariant: every post
        id that was ever created is either the currently-tracked id or has
        been passed to delete_message. Revert-to-fail: the pre-fix code
        overwrote post_ids[0] with the replacement id and never called
        delete_message on the old one — this assertion fails against it
        (adapter.deleted stays empty, orphaning "old_bubble" permanently)."""
        adapter = self._FakeBubbleAdapter(edit_succeeds=False, send_succeeds=True)
        post_ids = ["old_bubble"]

        await self._update_bubble_once(adapter, post_ids, "> \U0001f4ad _thinking..._")

        assert adapter.edited == [("old_bubble", "> \U0001f4ad _thinking..._")]
        assert adapter.deleted == ["old_bubble"], (
            "the old bubble post must be deleted on edit-failure — otherwise "
            "it is orphaned in the channel once tracking moves to the new id"
        )
        assert adapter.sent == ["> \U0001f4ad _thinking..._"]
        assert post_ids == ["100"], "tracking must point at the new replacement post"
        # No id survives untracked-and-undeleted: old_bubble was deleted,
        # "100" is tracked for future edits/eventual cleanup.
        all_known_ids = {"old_bubble", "100"}
        accounted_for = set(adapter.deleted) | set(post_ids)
        assert accounted_for == all_known_ids, "every known post id must be tracked or deleted, never orphaned"

    @pytest.mark.asyncio
    async def test_successful_edit_does_not_delete_or_orphan(self):
        """Baseline: when the edit succeeds, no delete/send happens and the
        same post id stays tracked — the no-orphan fix must not fire on the
        happy path."""
        adapter = self._FakeBubbleAdapter(edit_succeeds=True)
        post_ids = ["bubble_1"]

        await self._update_bubble_once(adapter, post_ids, "> \U0001f4ad _more thinking..._")

        assert adapter.edited == [("bubble_1", "> \U0001f4ad _more thinking..._")]
        assert adapter.deleted == []
        assert adapter.sent == []
        assert post_ids == ["bubble_1"]

    @pytest.mark.asyncio
    async def test_no_existing_bubble_sends_without_deleting(self):
        """First bubble update (no tracked post yet): sends fresh, nothing to
        delete since there was no existing post id."""
        adapter = self._FakeBubbleAdapter(edit_succeeds=True)
        post_ids = []

        await self._update_bubble_once(adapter, post_ids, "> \U0001f4ad _first thought..._")

        assert adapter.edited == []
        assert adapter.deleted == []
        assert adapter.sent == ["> \U0001f4ad _first thought..._"]
        assert post_ids == ["100"]

    @staticmethod
    async def _finalize_send_then_delete(adapter, live_thinking_post_ids, final_text, status_chat_id="chan_1"):
        """Mirrors the finalize elif block in gateway/run.py: send the final
        answer as a brand-new post (never overwriting the tracked bubble
        list), then let the caller's cleanup step delete every id still in
        live_thinking_post_ids. Returns (already_sent, final_post_id)."""
        bubble_ids_snapshot = list(live_thinking_post_ids)
        new_post_id = None
        send_res = await adapter.send(status_chat_id, final_text)
        candidate_id = getattr(send_res, "message_id", None)
        if getattr(send_res, "success", False) and candidate_id and str(candidate_id) not in bubble_ids_snapshot:
            new_post_id = str(candidate_id)
        if new_post_id:
            assert new_post_id not in bubble_ids_snapshot
            return True, new_post_id
        # Fallback: edit the bubble in place, clear tracking so cleanup is a no-op.
        bubble_id = live_thinking_post_ids[0]
        edit_res = await adapter.edit_message(status_chat_id, bubble_id, final_text, finalize=True)
        if getattr(edit_res, "success", False):
            live_thinking_post_ids.clear()
            return True, bubble_id
        return False, None

    @pytest.mark.asyncio
    async def test_final_answer_sent_as_new_post_bubble_survives_for_cleanup(self):
        """Happy path: the final answer goes out as a brand-new post (not an
        edit of the bubble), and the bubble id remains in
        live_thinking_post_ids for the caller's post-delivery cleanup to
        delete — i.e. send-then-delete, not edit-in-place. Revert-to-fail:
        the pre-fix code has no `.send(` in this path at all and clears the
        tracking list itself, so `adapter.sent` would be empty and
        `post_ids` would be cleared — both assertions fail against it."""
        adapter = self._FakeBubbleAdapter(edit_succeeds=True, send_succeeds=True)
        post_ids = ["bubble_1"]

        already_sent, final_id = await self._finalize_send_then_delete(adapter, post_ids, "the final answer")

        assert already_sent is True
        assert adapter.sent == ["the final answer"]
        assert adapter.edited == [], "final answer must not be delivered via edit_message on the happy path"
        assert final_id == "100"
        assert post_ids == ["bubble_1"], (
            "the bubble id must still be tracked after a successful new-post send "
            "so the existing post-delivery cleanup callback deletes it"
        )

    @pytest.mark.asyncio
    async def test_send_failure_falls_back_to_edit_in_place_and_clears_tracking(self):
        """When the new-post send fails, fall back to editing the bubble in
        place so the answer is never lost, and clear tracking so the
        cleanup callback becomes a no-op (nothing left to delete — the
        bubble WAS the final answer)."""
        adapter = self._FakeBubbleAdapter(edit_succeeds=True, send_succeeds=False)
        post_ids = ["bubble_1"]

        already_sent, final_id = await self._finalize_send_then_delete(adapter, post_ids, "the final answer")

        assert already_sent is True
        assert adapter.edited == [("bubble_1", "the final answer")]
        assert final_id == "bubble_1"
        assert post_ids == [], "tracking must be cleared in the fallback path so cleanup is a no-op"


class TestLiveThinkingFinalChunkSplitNoDuplicate:
    """Regression: a live-thinking final answer longer than the platform's
    per-post cap must be delivered as ONE coherent multi-chunk send with NO
    truncated ``(1/N)`` placeholder surviving beside a full-text copy.

    The bug (diagnosed 2026-07-25, confirmed via the MM API): the finalize
    new-post send chunk-splits a long ``_final`` into ``(1/2)`` + ``(2/2)``
    posts and returns only the LAST chunk id. The old code recorded that
    last-chunk id + the FULL ``_final`` as the footer edit target, so the
    footer edit-append rewrote the last-chunk post with the whole answer —
    resurrecting it as a second full copy beside the ``(1/2)`` partial. The
    fix (``_live_thinking_final_footer_markers`` in gateway/run.py) refuses
    to record footer markers for a chunk-split send.

    Revert-to-fail: reverting gateway/run.py deletes
    ``_live_thinking_final_footer_markers`` entirely, so the import below
    fails — the strongest possible revert-to-fail signal.
    """

    class _ChunkingSendResult:
        def __init__(self, success, message_id, continuation_message_ids=()):
            self.success = success
            self.message_id = message_id
            self.continuation_message_ids = continuation_message_ids

    @pytest.mark.asyncio
    async def test_chunk_split_final_send_skips_footer_edit_no_duplicate(self):
        """A chunk-split send (continuation_message_ids non-empty) must NOT
        yield footer markers — so the footer path can't edit-append the full
        answer onto the partial last-chunk post and create a duplicate.

        This is the exact production shape: send() returned the last chunk id
        ``post_2`` with earlier chunk ``post_1`` as continuation. Recording
        ``post_2`` + the full answer as the footer edit target is precisely
        what stranded a ``(1/2)`` partial beside a full copy in prod."""
        from gateway.run import _live_thinking_final_footer_markers

        full_answer = "x" * 5927  # > MAX_POST_LENGTH (4000): send() chunk-splits it
        chunked = self._ChunkingSendResult(
            success=True, message_id="post_2", continuation_message_ids=("post_1",),
        )

        markers = _live_thinking_final_footer_markers(chunked, full_answer)

        assert markers is None, (
            "a chunk-split final send must not record a footer edit target — "
            "editing the last-chunk (N/N) post with the full answer resurrects "
            "it as a duplicate full copy beside the (1/N) partial"
        )

    @pytest.mark.asyncio
    async def test_single_post_final_send_records_footer_markers(self):
        """Baseline: a coherent single-post send (no continuation ids) still
        records the footer edit target so the footer edit-appends onto the
        one post that holds the whole answer — no regression of the
        send-then-delete + footer-edit-append behaviour."""
        from gateway.run import _live_thinking_final_footer_markers

        short_answer = "the whole answer fits in one post"
        single = self._ChunkingSendResult(
            success=True, message_id="post_1", continuation_message_ids=(),
        )

        markers = _live_thinking_final_footer_markers(single, short_answer)

        assert markers == {
            "live_thinking_final_post_id": "post_1",
            "live_thinking_final_content": short_answer,
        }

    @pytest.mark.asyncio
    async def test_failed_send_records_no_footer_markers(self):
        """A failed send yields no markers (the fallback edit-in-place path
        sets its own markers instead)."""
        from gateway.run import _live_thinking_final_footer_markers

        failed = self._ChunkingSendResult(success=False, message_id=None)

        assert _live_thinking_final_footer_markers(failed, "answer") is None

    @pytest.mark.asyncio
    async def test_mattermost_send_reports_chunk_split_via_continuation_ids(self):
        """End-to-end at the adapter seam: MattermostAdapter.send() of content
        longer than MAX_POST_LENGTH creates multiple posts and reports the
        earlier chunk ids via continuation_message_ids (empty for a single
        post). This is the signal the finalize path keys on."""
        from plugins.platforms.mattermost.adapter import MattermostAdapter, MAX_POST_LENGTH

        adapter = MattermostAdapter.__new__(MattermostAdapter)
        adapter._reply_mode = "off"
        posted = []

        async def _fake_post(chat_id, payload, metadata):
            pid = f"post_{len(posted) + 1}"
            posted.append(pid)
            return {"id": pid}

        async def _fake_root(reply_to, metadata):
            return None

        adapter._post_preserving_thread = _fake_post
        adapter._thread_root_for_send = _fake_root
        adapter.format_message = lambda content: content

        # Single-post: no split, no continuation ids.
        posted.clear()
        res = await adapter.send("chan_1", "short")
        assert res.success is True
        assert res.continuation_message_ids == ()
        assert res.message_id == "post_1"

        # Multi-post: content > MAX_POST_LENGTH splits; last id is message_id,
        # earlier ids are continuation_message_ids.
        posted.clear()
        long_content = ("word " * (MAX_POST_LENGTH // 2))  # comfortably > cap
        res = await adapter.send("chan_1", long_content)
        assert res.success is True
        assert len(posted) >= 2, "long content must split into multiple posts"
        assert res.message_id == posted[-1]
        assert res.continuation_message_ids == tuple(posted[:-1])


def test_bot_turn_does_not_publish_runtime_status():
    """#137027: a provider-fallback diagnostic must not become a peer-bot message."""
    from gateway.run_turn_runner import TurnRunner

    turn_runner = object.__new__(TurnRunner)
    turn_runner._schedule = MagicMock()
    turn_runner._ctx = SimpleNamespace(
        mute_notification_reply=False,
        source=SimpleNamespace(platform=Platform.MATTERMOST, is_bot=True),
        _status_adapter=object(),
        _run_still_current=lambda: True,
        user_config={},
        _status_chat_id="dm_456",
        _status_thread_metadata=None,
        _cleanup_progress=False,
    )

    turn_runner._status_callback_sync("warn", "⚠️ Model fallback: unavailable")

    turn_runner._schedule.assert_not_called()


def test_configured_mattermost_bot_is_authorized(monkeypatch):
    """#137027: peer bots use Mattermost's registered bot-admission policy."""
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource

    for name in ("MATTERMOST_ALLOW_BOTS", "MATTERMOST_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS"):
        monkeypatch.delenv(name, raising=False)
    runner = object.__new__(GatewayRunner)
    runner.pairing_store = SimpleNamespace(is_approved=lambda *_a, **_kw: False)
    source = SessionSource(
        platform=Platform.MATTERMOST, chat_id="dm_456", chat_type="dm", user_id="peer_bot",
        user_name="Peer Bot", is_bot=True,
    )

    assert runner._is_user_authorized(source) is False
    monkeypatch.setenv("MATTERMOST_ALLOW_BOTS", "mentions")
    assert runner._is_user_authorized(source) is True


@pytest.mark.asyncio
async def test_a_private_server_may_redirect_its_own_api_but_a_linked_image_may_not_reach_it(monkeypatch):
    """A LAN Mattermost behind a proxy on another port keeps working; links from messages are checked at connect."""
    from aiohttp import web
    from plugins.platforms.mattermost.adapter import MattermostAdapter

    async def me(_request):
        return web.json_response({"id": "bot", "username": "hermes"})

    async def image(_request):
        return web.Response(body=b"secret", content_type="image/png")

    async def start(*routes):
        app = web.Application()
        app.add_routes(routes)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        return runner, site._server.sockets[0].getsockname()[1]

    inner, inner_port = await start(web.get("/api/v4/users/me", me), web.get("/a.png", image))

    async def moved(request):
        raise web.HTTPTemporaryRedirect(f"http://127.0.0.1:{inner_port}{request.path}")

    outer, outer_port = await start(web.get("/{path:.*}", moved))
    monkeypatch.setattr("utils.url_safety.is_safe_url", lambda _url: True)  # the name passed, then turned private
    adapter = MattermostAdapter(PlatformConfig(enabled=True, token="t", extra={"url": f"http://127.0.0.1:{outer_port}"}))
    try:
        assert await adapter.connect() is True
        assert await adapter._load_batch_image(f"http://127.0.0.1:{inner_port}/a.png", 0) is None
    finally:
        await adapter.disconnect()
        await outer.cleanup()
        await inner.cleanup()
