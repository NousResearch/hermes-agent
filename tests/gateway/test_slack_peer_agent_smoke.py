"""
Repeatable smoke tests for Slack peer-agent routing invariants.

Run this file directly after Slack gateway config changes or deploys.
"""

import sys
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform, PlatformConfig
from tests.gateway.test_slash_access_dispatch import _make_runner


def _ensure_slack_mock():
    """Install mock slack modules so SlackAdapter can be imported."""
    if "slack_bolt" in sys.modules and hasattr(sys.modules["slack_bolt"], "__file__"):
        return

    slack_bolt = MagicMock()
    slack_bolt.async_app.AsyncApp = MagicMock
    slack_bolt.adapter.socket_mode.async_handler.AsyncSocketModeHandler = MagicMock

    slack_sdk = MagicMock()
    slack_sdk.web.async_client.AsyncWebClient = MagicMock

    for name, mod in [
        ("slack_bolt", slack_bolt),
        ("slack_bolt.async_app", slack_bolt.async_app),
        ("slack_bolt.adapter", slack_bolt.adapter),
        ("slack_bolt.adapter.socket_mode", slack_bolt.adapter.socket_mode),
        ("slack_bolt.adapter.socket_mode.async_handler", slack_bolt.adapter.socket_mode.async_handler),
        ("slack_sdk", slack_sdk),
        ("slack_sdk.web", slack_sdk.web),
        ("slack_sdk.web.async_client", slack_sdk.web.async_client),
    ]:
        sys.modules.setdefault(name, mod)



_ensure_slack_mock()

import plugins.platforms.slack.adapter as _slack_mod

_slack_mod.SLACK_AVAILABLE = True

from plugins.platforms.slack.adapter import SlackAdapter


BOT_USER_ID = "U_TARGET_BOT"
PEER_USER_ID = "U_PEER_BOT"
TEAM_ID = "T_SMOKE"
CHANNEL_ID = "C_SMOKE"
THREAD_TS = "1700000000.100000"
REPLY_TS = "1700000000.200000"


def _make_event(
    *,
    text: str,
    user: str,
    ts: str,
    thread_ts: str | None = None,
    bot_id: str | None = None,
) -> dict:
    event = {
        "text": text,
        "user": user,
        "channel": CHANNEL_ID,
        "channel_type": "channel",
        "team": TEAM_ID,
        "ts": ts,
    }
    if thread_ts is not None:
        event["thread_ts"] = thread_ts
    if bot_id is not None:
        event["bot_id"] = bot_id
    return event


def _assert_peer_agent_preflight(adapter: SlackAdapter) -> None:
    assert adapter._slack_require_mention() is True, (
        "config: slack.require_mention must be true for the peer-agent smoke target"
    )
    assert adapter._slack_strict_mention() is True, (
        "config: slack.strict_mention must be true so stale thread state cannot wake peers"
    )
    assert str(adapter.config.extra.get("allow_bots", "")).lower().strip() == "mentions", (
        "config: slack.allow_bots must be 'mentions' for peer-agent routing smoke"
    )
    assert adapter._slack_allowed_channels() == set(), (
        "config: slack.allowed_channels must stay empty for the documented smoke profile"
    )
    assert adapter._app is not None and getattr(adapter._app, "client", None) is not None, (
        "platform_connectivity: Slack client must be initialized before routing smoke runs"
    )
    assert adapter._bot_user_id, (
        "bot_identity: Slack auth_test must resolve a bot user id before routing smoke runs"
    )


@pytest.fixture()
def smoke_adapter():
    config = PlatformConfig(
        enabled=True,
        token="xoxb-fake-token",
        extra={
            "require_mention": True,
            "strict_mention": True,
            "allow_bots": "mentions",
            "allowed_channels": "",
        },
    )
    adapter = SlackAdapter(config)
    adapter._app = MagicMock()
    adapter._app.client = AsyncMock()
    adapter._bot_user_id = BOT_USER_ID
    adapter._team_bot_user_ids = {TEAM_ID: BOT_USER_ID}
    adapter._channel_team = {}
    adapter._running = True
    adapter.handle_message = AsyncMock()
    adapter._resolve_user_name = AsyncMock(return_value="Smoke User")
    adapter._fetch_thread_context = AsyncMock(return_value="")
    adapter._fetch_thread_parent_text = AsyncMock(return_value="Parent mention")
    return adapter


class TestSlackPeerAgentSmoke:

    @pytest.mark.asyncio
    async def test_human_message_with_current_mention_routes(self, smoke_adapter):
        event = _make_event(
            text=f"<@{BOT_USER_ID}> summarize the deploy status",
            user="U_HUMAN",
            ts=REPLY_TS,
        )

        await smoke_adapter._handle_slack_message(event)

        smoke_adapter.handle_message.assert_awaited_once()
        msg_event = smoke_adapter.handle_message.await_args.args[0]
        assert msg_event.text == "summarize the deploy status", (
            "routing_logic: human @mentions must route and strip the current target mention"
        )
        assert msg_event.source.thread_id == REPLY_TS
        smoke_adapter._fetch_thread_context.assert_not_awaited()


    @pytest.mark.asyncio
    async def test_peer_bot_with_current_explicit_mention_routes(self, smoke_adapter):
        smoke_adapter._bot_message_ts.add(THREAD_TS)
        smoke_adapter._has_active_session_for_thread = MagicMock(return_value=False)

        event = _make_event(
            text=f"<@{BOT_USER_ID}> please take over this thread",
            user=PEER_USER_ID,
            bot_id="B_PEER",
            ts=REPLY_TS,
            thread_ts=THREAD_TS,
        )

        await smoke_adapter._handle_slack_message(event)

        smoke_adapter.handle_message.assert_awaited_once()
        msg_event = smoke_adapter.handle_message.await_args.args[0]
        assert msg_event.text == "please take over this thread", (
            "routing_logic: explicit peer-bot @mentions must still route in allow_bots=mentions mode"
        )
        assert smoke_adapter._mentioned_threads == set(), (
            "routing_logic: strict peer-agent mode must not persist thread mentions after routing"
        )
        smoke_adapter._fetch_thread_context.assert_awaited_once()



    @pytest.mark.asyncio
    async def test_peer_bot_known_only_via_users_info_arrives_flagged_as_bot(self, smoke_adapter):
        """A peer agent posting as a bot *user* (no bot_id/subtype) passes the drop gates under
        allow_bots=mentions via users.info; it must reach the gateway as a bot, or the bot loop
        guard and SLACK_ALLOW_BOTS never see it (#143370)."""
        smoke_adapter._get_client = lambda *_a, **_kw: smoke_adapter._app.client
        smoke_adapter._app.client.users_info = AsyncMock(
            return_value={"ok": True, "user": {"is_bot": True, "profile": {}}})

        await smoke_adapter._handle_slack_message(_make_event(
            text=f"<@{BOT_USER_ID}> your turn", user=PEER_USER_ID, ts=REPLY_TS))

        smoke_adapter.handle_message.assert_awaited_once()
        assert smoke_adapter.handle_message.await_args.args[0].source.is_bot is True

    @pytest.mark.asyncio
    async def test_peer_bot_early_authorization_uses_cached_users_info_verdict(self, smoke_adapter):
        """A bot with no payload bot markers must not be rejected as an unlisted human
        before SLACK_ALLOW_BOTS=mentions can grant it access (#143370)."""
        smoke_adapter._get_client = lambda *_a, **_kw: smoke_adapter._app.client
        smoke_adapter._app.client.users_info = AsyncMock(
            return_value={"ok": True, "user": {"is_bot": True, "profile": {}}})
        checked_bot_flags = []

        def authorize_bot_only(user_id, chat_type, chat_id, *, is_bot=False, thread_id=None):
            checked_bot_flags.append(is_bot)
            return user_id == PEER_USER_ID and is_bot

        smoke_adapter.set_authorization_check(authorize_bot_only)

        await smoke_adapter._handle_slack_message(_make_event(
            text=f"<@{BOT_USER_ID}> your turn", user=PEER_USER_ID, ts=REPLY_TS))

        assert checked_bot_flags and checked_bot_flags[0] is True
        smoke_adapter.handle_message.assert_awaited_once()
        assert smoke_adapter.handle_message.await_args.args[0].source.is_bot is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("sender", "lists", "runs"), [
        pytest.param({"user": "U_HUMAN"}, {}, True, id="human"),
        pytest.param({"user": PEER_USER_ID, "bot_id": "B_PEER"}, {}, False, id="bot-no-list"),
        pytest.param({"user": PEER_USER_ID, "bot_id": "B_PEER"},
                     {"group_user_allowed_commands": ["restart"]}, True, id="bot-allowed-command"),
        pytest.param({"user": PEER_USER_ID, "bot_id": "B_PEER"},
                     {"group_allow_admin_from": [PEER_USER_ID]}, True, id="bot-admin"),
    ])
    async def test_peer_bot_mention_runs_a_command_only_if_a_list_permits_it(
        self, smoke_adapter, sender, lists, runs
    ):
        """``@hermes /restart`` from an admitted peer bot, through the adapter and the real runner."""
        await smoke_adapter._handle_slack_message(_make_event(text=f"<@{BOT_USER_ID}> /restart", ts=REPLY_TS, **sender))
        event = smoke_adapter.handle_message.await_args.args[0]
        assert event.source.is_bot is ("bot_id" in sender)
        assert event.get_command() == "restart"

        runner = _make_runner(platform=Platform.SLACK, platform_extra=lists)
        runner._handle_restart_command = AsyncMock(return_value="restart-handled")
        reply = await runner._handle_message(event)

        assert (reply == "restart-handled") is runs
        assert runner._handle_restart_command.await_count == int(runs)
