from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from tests.gateway.test_slack import SlackAdapter  # installs the Slack SDK stand-in


def _make_runner(config: GatewayConfig) -> GatewayRunner:
    runner = object.__new__(GatewayRunner)
    runner.config = config
    runner.adapters = {}
    runner._model = "openai/gpt-4.1-mini"
    runner._base_url = None
    return runner


@pytest.mark.asyncio
async def test_preprocess_includes_slack_author_mention_for_shared_thread():
    """Shared Slack threads expose the current author's verifiable user ID
    next to the display name so 'mention me again' requests can bind the
    mention to the CURRENT speaker (#17916)."""
    runner = _make_runner(
        GatewayConfig(
            platforms={
                Platform.SLACK: PlatformConfig(enabled=True, token="fake"),
            },
        )
    )
    source = SessionSource(
        platform=Platform.SLACK,
        chat_id="C123",
        chat_name="team-channel",
        chat_type="group",
        user_id="U123",
        user_name="Alice",
        thread_id="171.000",
    )
    event = MessageEvent(text="mention me again", source=source)

    result = await runner._prepare_inbound_message_text(
        event=event,
        source=source,
        history=[],
    )

    assert result == "[Alice | Slack user <@U123>] mention me again"


@pytest.mark.asyncio
@pytest.mark.parametrize(("channel_type", "channel", "expected"), [
    ("mpim", "C123", "[Alice | Slack user <@U123>] hi"),
    ("im", "D123", "hi"),
])
async def test_slack_dm_sender_for_new_and_busy_turns(channel_type, channel, expected):
    config = PlatformConfig(enabled=True, token="fake", extra={"dm_top_level_threads_as_sessions": False})
    adapter = SlackAdapter(config)
    adapter._app = MagicMock()
    adapter._app.client = AsyncMock()
    adapter._app.client.users_info.return_value = {"user": {"profile": {"display_name": "Alice"}}}
    adapter._bot_user_id, adapter._running, adapter.handle_message = "U_BOT", True, AsyncMock()
    await adapter._handle_slack_message({
        "text": "<@U_BOT> hi", "user": "U123", "channel": channel, "channel_type": channel_type,
        "team": "T1", "ts": "1.000001",
    })
    event = adapter.handle_message.call_args[0][0]
    runner = _make_runner(GatewayConfig(platforms={Platform.SLACK: config}))

    assert event.source.chat_type == "dm"
    assert await runner._prepare_inbound_message_text(event=event, source=event.source, history=[]) == expected
    assert runner._steer_text_with_origin(event.text, event).endswith(f"\n\n{expected}")


