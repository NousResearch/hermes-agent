"""Slack sender policy at the adapter's inbound boundaries, without a live workspace."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.slack.adapter import SlackAdapter


@pytest.fixture
def adapter():
    slack = SlackAdapter(PlatformConfig(enabled=True, extra={"workspace_members_only": True}))
    client = AsyncMock()
    client.users_info.return_value = member()
    client.conversations_info.return_value = {"ok": True, "channel": {"name": "general"}}
    slack._team_clients = {"TLOCAL": client}
    slack._app = SimpleNamespace(client=client)
    slack._bot_user_id = "UBOT"
    slack.set_authorization_check(lambda *args, **kwargs: True)
    slack.handle_message = AsyncMock()
    return slack


def member(**fields):
    return {"ok": True, "user": {"id": "UONE", "team_id": "TLOCAL", "deleted": False,
            "is_bot": False, "is_restricted": False, "is_ultra_restricted": False, **fields}}


async def message(slack, ts, channel="D1", **fields):
    await slack._handle_slack_message({
        "type": "message", "user": "UONE", "channel": channel, "team": "TLOCAL",
        "ts": ts, "client_msg_id": ts, "text": "<@UBOT> hello", **fields,
    }, {"team_id": "TLOCAL"})


@pytest.mark.asyncio
async def test_membership_follows_the_actor_not_the_display_cache(adapter):
    lookup = adapter._team_clients["TLOCAL"].users_info
    await message(adapter, "100.1")
    adapter.handle_message.assert_awaited_once()
    lookup.return_value = member(is_restricted=True)
    await message(adapter, "100.2")
    adapter.handle_message.assert_awaited_once()
    lookup.return_value = member()
    await message(adapter, "100.3")
    assert adapter.handle_message.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("actor", [
    {"team_id": "TOTHER"}, {"id": "UOTHER"}, {"deleted": True}, {"is_invited_user": True},
    {"is_restricted": True}, {"is_ultra_restricted": True}, {"is_restricted": None},
    {"is_stranger": True}, {"is_bot": True},
])
async def test_an_authorized_mention_still_needs_a_full_local_member(adapter, actor):
    adapter._team_clients["TLOCAL"].users_info.return_value = member(**actor)
    await message(adapter, "101.1", "C1", is_ext_shared_channel=True)
    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_native_slash_uses_its_own_install_and_rejects_failed_lookups(adapter):
    command = {"command": "/stop", "user_id": "UONE", "team_id": "TSECOND", "channel_id": "C2"}
    other = adapter._team_clients["TSECOND"] = AsyncMock()
    other.users_info.side_effect = [TimeoutError(), {"ok": False}, member(), member(team_id="TSECOND")]
    for _ in range(3):
        await adapter._handle_slash_command(command.copy())
    adapter.handle_message.assert_not_awaited()
    await adapter._handle_slash_command(command.copy())
    adapter.handle_message.assert_awaited_once()
    assert adapter.handle_message.await_args.args[0].source.scope_id == "TSECOND"
    adapter._team_clients["TLOCAL"].users_info.assert_not_awaited()


@pytest.mark.asyncio
async def test_revoked_click_does_not_consume_a_pending_approval(adapter, monkeypatch):
    from approval import gate

    decisions = []
    monkeypatch.setattr(gate, "resolve_gateway_approval_card", lambda *a, **kw: decisions.append(kw["actor_id"]))
    body = {"channel": {"id": "C1"}, "team": {"id": "TLOCAL"}, "user": {"id": "UONE"},
            "message": {"ts": "101.1", "blocks": []}}
    action = {"action_id": "hermes_approve_once", "value": "session"}
    adapter._approval_resolved["101.1"] = False
    ack = AsyncMock()
    client = adapter._team_clients["TLOCAL"]
    client.users_info.return_value = member(is_restricted=True)
    await adapter._handle_approval_action(ack, body, action)
    ack.assert_awaited_once()
    assert not decisions
    client.users_info.return_value = member()
    await adapter._handle_approval_action(ack, body, action)
    assert decisions == ["UONE"]


@pytest.mark.asyncio
async def test_explicit_bot_mentions_still_work_but_an_app_id_is_not_a_bot_identity(adapter):
    adapter.config.extra["allow_bots"] = "mentions"
    client = adapter._team_clients["TLOCAL"]
    client.users_info.return_value = member(is_restricted=True)
    await message(adapter, "102.1", "C1", app_id="A1", client_msg_id=None)
    adapter.handle_message.assert_not_awaited()
    await message(adapter, "102.2", "C1", user="UPEER", bot_id="B1", text="status")
    adapter.handle_message.assert_not_awaited()
    await message(adapter, "102.3", "C1", user="UPEER", bot_id="B1")
    adapter.handle_message.assert_awaited_once()
    assert adapter.handle_message.await_args.args[0].source.is_bot


@pytest.mark.asyncio
async def test_reaction_uses_the_envelope_install_and_the_reactor(adapter):
    adapter.config.extra["reaction_triggers"] = "thumbsup"
    other = adapter._team_clients["TSECOND"] = AsyncMock()
    other.conversations_replies.return_value = {"messages": []}
    other.users_info.return_value = member(team_id="TSECOND", is_restricted=True)
    event = {"user": "UONE", "reaction": "thumbsup", "item_user": "UOTHER", "event_ts": "103.1",
             "item": {"type": "message", "channel": "C1", "ts": "100.1"}}
    body = {"authorizations": [{"team_id": "TSECOND"}]}
    await adapter._handle_slack_reaction(event, body=body)
    adapter.handle_message.assert_not_awaited()
    other.users_info.return_value = member(team_id="TSECOND")
    await adapter._handle_slack_reaction(dict(event, event_ts="103.2"), body=body)
    adapter.handle_message.assert_awaited_once()
    source = adapter.handle_message.await_args.args[0].source
    assert (source.scope_id, source.user_id) == ("TSECOND", "UONE")


@pytest.mark.asyncio
async def test_membership_does_not_override_a_profile_denial_or_a_channel_filter(adapter):
    adapter.set_authorization_check(lambda *args, **kwargs: False)
    await message(adapter, "104.1")
    adapter.set_authorization_check(lambda *args, **kwargs: True)
    adapter.config.extra["allowed_channels"] = ["C2"]
    await message(adapter, "104.2", "C1")
    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_mpim_checks_membership_and_still_requires_a_mention(adapter):
    client = adapter._team_clients["TLOCAL"]
    await message(adapter, "105.1", "G1", channel_type="mpim", text="hello")
    client.users_info.return_value = member(is_ultra_restricted=True)
    await message(adapter, "105.2", "G1", channel_type="mpim")
    adapter.handle_message.assert_not_awaited()
    client.users_info.return_value = member(is_app_user=True)
    await message(adapter, "105.3", "G1", channel_type="mpim")
    adapter.handle_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_plugin_actions_ack_a_guest_without_invoking_the_handler(adapter, monkeypatch):
    from hermes_cli import plugins

    callbacks = {}
    adapter._app.action = lambda key: lambda handler: callbacks.update({key: handler})
    plugin = AsyncMock()
    manager = SimpleNamespace(get_slack_action_handlers=lambda: [("custom", plugin, "sample")])
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    adapter._register_plugin_action_handlers()
    ack = AsyncMock()
    body = {"team": {"id": "TLOCAL"}, "user": {"id": "UONE"}}
    client = adapter._team_clients["TLOCAL"]
    client.users_info.return_value = member(is_restricted=True)
    await callbacks["custom"](ack, body, {})
    ack.assert_awaited_once_with()
    plugin.assert_not_awaited()
    client.users_info.return_value = member()
    await callbacks["custom"](ack, body, {})
    plugin.assert_awaited_once_with(ack, body, {})
    ack.assert_awaited_once_with()  # an admitted plugin owns its own ack
    adapter.set_authorization_check(lambda *args, **kwargs: False)
    await callbacks["custom"](ack, body, {})
    assert ack.await_count == 2
    plugin.assert_awaited_once()


@pytest.mark.asyncio
async def test_file_fallback_checks_the_sharer_not_the_uploader(adapter):
    client = adapter._team_clients["TLOCAL"]
    client.files_info.return_value = {"ok": True, "file": {
        "id": "F1", "mimetype": "video/mp4", "user": "UOWNER"}}
    client.users_info.return_value = member(is_restricted=True)
    await adapter._handle_slack_file_shared(
        {"file_id": "F1", "channel_id": "D1", "user_id": "UONE", "event_ts": "106.1"},
        {"team_id": "TLOCAL"})
    client.users_info.assert_any_await(user="UONE")
    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_membership_is_opt_in_and_invalid_settings_are_not_silently_disabled():
    with pytest.raises(ValueError, match="workspace_members_only"):
        SlackAdapter(PlatformConfig(enabled=True, extra={"workspace_members_only": "typo"}))
    slack = SlackAdapter(PlatformConfig(enabled=True))
    slack.handle_message = AsyncMock()
    await slack._handle_slash_command({"command": "/stop", "user_id": "UONE", "channel_id": "D1"})
    slack.handle_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_missing_file_sharer_cannot_borrow_the_uploaders_membership(adapter):
    client = adapter._team_clients["TLOCAL"]
    client.files_info.return_value = {"ok": True, "file": {
        "id": "F2", "mimetype": "video/mp4", "user": "UONE"}}
    await adapter._handle_slack_file_shared(
        {"file_id": "F2", "channel_id": "D1", "event_ts": "107.1"}, {"team_id": "TLOCAL"})
    client.files_info.assert_not_awaited()
    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_user_token_posts_are_checked_as_humans(adapter):
    adapter.config.extra.update(api_human_users=["UONE"], allow_bots="all")
    client = adapter._team_clients["TLOCAL"]
    await message(adapter, "108.1", app_id="A1", client_msg_id=None)
    adapter.handle_message.assert_awaited_once()
    assert not adapter.handle_message.await_args.args[0].source.is_bot
    client.users_info.return_value = member(is_restricted=True)
    await message(adapter, "108.2", app_id="A1", client_msg_id=None)
    adapter.handle_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_guest_cannot_seed_a_dm_session_or_receive_prompts(adapter):
    adapter.config.extra["suggested_prompts"] = [{"title": "Help", "message": "help"}]
    adapter._session_store = Mock()
    client = adapter._team_clients["TLOCAL"]
    client.users_info.return_value = member(is_restricted=True)
    home = {"tab": "messages", "channel": "D1", "user": "UONE"}
    thread = {"assistant_thread": {"channel_id": "D1", "user_id": "UONE", "thread_ts": "109.1"}}
    await adapter._handle_app_home_opened(home)
    await adapter._handle_assistant_thread_lifecycle_event(thread)
    adapter._session_store.get_or_create_session.assert_not_called()
    client.assistant_threads_setSuggestedPrompts.assert_not_awaited()
    client.users_info.return_value = member()
    await adapter._handle_app_home_opened(home)
    adapter._session_store.get_or_create_session.assert_called_once()
    client.assistant_threads_setSuggestedPrompts.assert_awaited_once()


@pytest.mark.asyncio
async def test_vault_submission_rechecks_membership_after_open(adapter):
    from plugins.platforms.slack.adapter_vault_code import _CodeCard

    submit = Mock(return_value=True)
    adapter._vault_code_cards()["card"] = _CodeCard(submit, "UONE", "TLOCAL", "example", expires_at=float("inf"))
    body = {"team": {"id": "TLOCAL"}, "user": {"id": "UONE"}, "trigger_id": "trigger"}
    client = adapter._team_clients["TLOCAL"]
    await adapter._handle_vault_code_open(AsyncMock(), body, {"value": "card"})
    view = client.views_open.await_args.kwargs["view"]
    view["state"] = {"values": {"hermes_vault_code_block": {"hermes_vault_code_value": {"value": "sample"}}}}
    client.users_info.return_value = member(is_restricted=True)
    await adapter._handle_vault_code_submit(AsyncMock(), body, view)
    submit.assert_not_called()
    client.users_info.return_value = member()
    await adapter._handle_vault_code_submit(AsyncMock(), body, view)
    submit.assert_called_once_with("sample")
