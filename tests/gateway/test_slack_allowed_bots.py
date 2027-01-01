"""Identity-scoped Slack bot admission, separate from human and channel policy."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.session import SessionSource
from gateway.run import GatewayRunner
from plugins.platforms.slack.adapter import SlackAdapter

PEER = "U0PEERBOT1"
SELF = "U0SELFBOT1"
HUMAN = "U0HUMAN001"


@pytest.fixture
def setup(monkeypatch):
    for key in ("SLACK_ALLOW_BOTS", "SLACK_ALLOWED_BOTS", "SLACK_ALLOWED_USERS",
                "SLACK_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SLACK_ALLOWED_BOTS", PEER)
    monkeypatch.setenv("SLACK_API_HUMAN_USERS", HUMAN)
    monkeypatch.setenv("SLACK_ALLOWED_USERS", HUMAN)
    adapter = SlackAdapter(PlatformConfig(enabled=True, extra={"strict_mention": True}))
    adapter._bot_user_id = SELF
    adapter._team_bot_user_ids = {"T_TEST": SELF}
    adapter._app = MagicMock()
    adapter._app.client = AsyncMock()
    adapter._running = True
    adapter.handle_message = AsyncMock()
    adapter._resolve_user_is_bot = AsyncMock(return_value=False)
    adapter._resolve_user_name = AsyncMock(return_value="Sender")
    adapter._resolve_channel_name = AsyncMock(return_value="Channel")
    adapter._fetch_thread_context = AsyncMock(return_value="")
    adapter._set_assistant_thread_title = AsyncMock()
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    runner.adapters = {Platform.SLACK: adapter}
    runner.pairing_store = SimpleNamespace(is_approved=lambda *_: False)
    adapter.set_authorization_check(runner._make_adapter_auth_check(Platform.SLACK))
    return adapter, runner


def event(user=PEER, *, channel="D_TEST", text="hello"):
    return {"type": "message", "user": user, "bot_id": "B0PEERBOT1",
            "app_id": "A0PEERAPP1", "text": text, "channel": channel,
            "channel_type": "im" if channel.startswith("D") else "channel",
            "team": "T_TEST", "ts": "1700000000.000001"}


def source(user=PEER, *, is_bot=True):
    return SessionSource(platform=Platform.SLACK, chat_id="D_TEST", chat_type="dm",
                         user_id=user, is_bot=is_bot)


@pytest.mark.asyncio
@pytest.mark.parametrize("channel,text,admitted", [
    ("D_TEST", "hello", True),
    ("C_TEST", "hello", False),
    ("C_TEST", f"<@{SELF}> hello", True),
])
async def test_peer_routing_keeps_bot_identity_and_channel_rules(setup, channel, text, admitted):
    adapter, runner = setup
    await adapter._handle_slack_message(event(channel=channel, text=text))
    assert adapter.handle_message.await_count == int(admitted)
    if admitted:
        delivered = adapter.handle_message.await_args.args[0]
        assert delivered.source.user_id == PEER
        assert delivered.source.is_bot is True
        assert runner._is_user_authorized(delivered.source) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("user", ["U_OTHER", SELF, None, ""])
async def test_other_self_and_missing_bot_users_denied(setup, monkeypatch, user):
    adapter, runner = setup
    # Listing self, blanks or another ID never admits an unlisted bot.
    monkeypatch.setenv("SLACK_ALLOWED_BOTS", f"{PEER},{SELF},,")
    await adapter._handle_slack_message(event(user))
    adapter.handle_message.assert_not_awaited()
    assert runner._is_user_authorized(source(user)) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("configured", [None, "", "*", "B0PEERBOT1", "A0PEERAPP1"])
async def test_no_default_wildcard_bot_or_app_id_grant(setup, monkeypatch, configured):
    adapter, runner = setup
    if configured is None:
        monkeypatch.delenv("SLACK_ALLOWED_BOTS")
    else:
        monkeypatch.setenv("SLACK_ALLOWED_BOTS", configured)
    assert await adapter._drop_bot_sender(event()) is True
    assert runner._is_user_authorized(source()) is False


def test_humans_still_need_human_authorization(setup):
    adapter, runner = setup
    assert runner._is_user_authorized(source(PEER, is_bot=False)) is False
    assert runner._is_user_authorized(source(HUMAN, is_bot=False)) is True
    assert adapter._event_declares_bot_sender({"user": HUMAN, "app_id": "A_FRONTEND"}) is False
    assert adapter._event_declares_bot_sender(event()) is True


@pytest.mark.asyncio
async def test_channel_allowlist_independent(setup):
    adapter, _ = setup
    adapter.config.extra["allowed_channels"] = ["C_OTHER"]
    await adapter._handle_slack_message(event(channel="C_TEST", text=f"<@{SELF}> hello"))
    adapter.handle_message.assert_not_awaited()


@pytest.mark.parametrize("callback", [True, False])
def test_early_auth_preserves_bot_marker(setup, callback):
    adapter, runner = setup
    if not callback:
        adapter.set_authorization_check(None)
        adapter._message_handler = runner._handle_message
    assert adapter._early_reject_unauthorized(PEER, "D_TEST", True, is_bot=True) is False
    assert adapter._early_reject_unauthorized(PEER, "D_TEST", True) is True


@pytest.mark.asyncio
async def test_unlabeled_peer_bot_preserves_bot_identity(setup):
    adapter, runner = setup
    adapter._resolve_user_is_bot = AsyncMock(return_value=True)
    raw = event()
    raw.pop("bot_id")
    raw.pop("app_id")
    await adapter._handle_slack_message(raw)
    delivered = adapter.handle_message.await_args.args[0]
    assert delivered.source.is_bot is True
    assert runner._is_user_authorized(delivered.source) is True


@pytest.mark.asyncio
async def test_scoped_env_does_not_borrow_default_allowlist(setup):
    from agent import secret_scope
    adapter, runner = setup
    previous = secret_scope.is_multiplex_active()
    secret_scope.set_multiplex_active(True)
    token = secret_scope.set_secret_scope({})
    try:
        assert await adapter._drop_bot_sender(event()) is True
        assert runner._is_user_authorized(source()) is False
        allowed_token = secret_scope.set_secret_scope({"SLACK_ALLOWED_BOTS": PEER})
        try:
            assert await adapter._drop_bot_sender(event()) is False
            assert runner._is_user_authorized(source()) is True
        finally:
            secret_scope.reset_secret_scope(allowed_token)
    finally:
        secret_scope.reset_secret_scope(token)
        secret_scope.set_multiplex_active(previous)


def test_trusted_relay_keeps_upstream_authorization(setup):
    _, runner = setup
    relayed = source("U_OTHER")
    relayed.delivered_via_upstream_relay = True
    assert runner._is_user_authorized(relayed) is True
    assert runner._is_user_authorized(relayed, allow_adapter_delegation=False) is False


def test_scoped_bot_grant_keeps_loop_guard(setup):
    _, runner = setup
    assert runner._is_user_authorized(source()) is True
    runner._bot_loop_guard = SimpleNamespace(blocked=lambda _: True)
    assert runner._is_user_authorized(source()) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["none", "mentions", "all"])
async def test_self_rejected_in_every_mode_even_if_allowlisted(setup, monkeypatch, mode):
    adapter, runner = setup
    monkeypatch.setenv("SLACK_ALLOW_BOTS", mode)
    monkeypatch.setenv("SLACK_ALLOWED_BOTS", SELF)
    assert await adapter._drop_bot_sender(event(SELF, text=f"<@{SELF}> hello")) is True
    if mode == "none":  # allowed_bots is then the only bot grant; it must not admit our own ID
        assert runner._is_user_authorized(source(SELF)) is False


@pytest.mark.asyncio
async def test_yaml_allowlist_and_env_precedence(setup, monkeypatch):
    adapter, runner = setup
    monkeypatch.delenv("SLACK_ALLOWED_BOTS")
    adapter.config.extra["allowed_bots"] = [PEER]
    assert await adapter._drop_bot_sender(event()) is False
    assert runner._is_user_authorized(source()) is True
    monkeypatch.setenv("SLACK_ALLOWED_BOTS", "U_OTHER")
    assert await adapter._drop_bot_sender(event()) is True
    assert runner._is_user_authorized(source()) is False
