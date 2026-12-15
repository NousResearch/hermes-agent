"""``role_authorized`` on a Discord event means a configured role admitted THIS actor.

The gateway trusts the flag before it reads its live allowlist, so a user admitted only by
``DISCORD_ALLOWED_USERS`` must not carry it: dropping that user from the list (an ``.env`` edit the
adapter's start-up copy never sees) has to refuse their next message, slash command or voice turn.
A member holding an allowed role, in the guild or through ``discord.dm_role_auth_guild``, keeps it.
"""
from __future__ import annotations

import os
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord
import hermes_yaml as yaml
import pytest

import gateway.run as gateway_run
from gateway.config import Platform, PlatformConfig, load_gateway_config
from gateway.config_loader import load_gateway_config_file
from gateway.session import SessionSource
from plugins.platforms.discord.adapter import DiscordAdapter

_ROLE, _GUILD, _CHANNEL, _BOT = 2, 222222, 700, 99
_LISTED, _MEMBER = 4242, 5151  # in DISCORD_ALLOWED_USERS, no role / holds _ROLE, not listed


@pytest.fixture
def env(monkeypatch):
    for var in ("DISCORD_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS",
                "DISCORD_ALLOWED_CHANNELS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", str(_LISTED))
    monkeypatch.setenv("DISCORD_ALLOWED_ROLES", str(_ROLE))
    return monkeypatch


def _dm_role_guild(monkeypatch, guild_id):
    import hermes_cli.config as cfg
    monkeypatch.setattr(cfg, "read_raw_config", lambda: {"discord": {"dm_role_auth_guild": guild_id}})


def _setup():
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    adapter._allowed_user_ids, adapter._allowed_role_ids = {str(_LISTED)}, {_ROLE}
    guild = SimpleNamespace(id=_GUILD, name="g")
    members = {
        _LISTED: SimpleNamespace(id=_LISTED, bot=False, roles=[], guild=guild, display_name="listed"),
        _MEMBER: SimpleNamespace(id=_MEMBER, bot=False, roles=[SimpleNamespace(id=_ROLE)], guild=guild,
                                 display_name="member"),
    }
    guild.get_member = members.get
    adapter._client = SimpleNamespace(user=SimpleNamespace(id=_BOT, bot=True),
                                      get_guild=lambda gid: guild if gid == _GUILD else None,
                                      get_channel=lambda _id: None)
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {Platform.DISCORD: adapter}
    return adapter, guild, members, runner


def _admit(adapter, author, *, guild):
    channel = (SimpleNamespace(id=_CHANNEL, parent_id=None) if guild is not None
               else MagicMock(spec=discord.DMChannel))
    message = SimpleNamespace(id=author.id, author=author, type=discord.MessageType.default, content="hi",
                              mentions=[], webhook_id=None, channel=channel, guild=guild)
    return adapter._discord_message_admission(message, claim=False)


def _source(user_id, role_authorized, chat_type="group"):
    return SessionSource(platform=Platform.DISCORD, chat_id=str(_CHANNEL), chat_type=chat_type,
                         user_id=str(user_id), guild_id=str(_GUILD), role_authorized=role_authorized)


def test_user_admitted_by_id_is_refused_once_dropped_from_the_live_allowlist(env):
    adapter, guild, members, runner = _setup()
    assert _admit(adapter, members[_LISTED], guild=guild) == (True, False)
    source = _source(_LISTED, False)
    assert runner._is_user_authorized(source) is True
    env.setenv("DISCORD_ALLOWED_USERS", "777")  # out-of-process .env edit
    assert runner._is_user_authorized(source) is False


def test_role_member_keeps_the_grant(env):
    adapter, guild, members, runner = _setup()
    assert _admit(adapter, members[_MEMBER], guild=guild) == (True, True)
    assert runner._is_user_authorized(_source(_MEMBER, True)) is True


@pytest.mark.parametrize("dm_guild, expected", [(_GUILD, (True, True)), (None, (False, False))])
def test_dm_role_grant_follows_dm_role_auth_guild(env, dm_guild, expected):
    _dm_role_guild(env, dm_guild)
    adapter, _guild, members, _runner = _setup()
    assert _admit(adapter, members[_MEMBER], guild=None) == expected


def test_dm_from_listed_user_carries_no_role_grant(env):
    _dm_role_guild(env, _GUILD)
    adapter, _guild, members, _runner = _setup()
    assert _admit(adapter, members[_LISTED], guild=None) == (True, False)


@pytest.mark.parametrize("user_id, expected", [(_LISTED, False), (_MEMBER, True)])
def test_slash_command_grant_matches_the_message_path(env, user_id, expected):
    adapter, guild, members, _runner = _setup()
    interaction = SimpleNamespace(user=members[user_id], guild=guild, channel_id=_CHANNEL,
                                  channel=SimpleNamespace(id=_CHANNEL, name="general"))
    assert adapter._evaluate_slash_authorization(interaction)[0] is True
    assert adapter._slash_role_grant(interaction) is expected


@pytest.mark.parametrize("user_id, expected", [(_LISTED, False), (_MEMBER, True)])
def test_slash_command_in_a_dm_grants_only_through_the_dm_role_guild(env, user_id, expected):
    _dm_role_guild(env, _GUILD)
    adapter, _guild, members, _runner = _setup()
    interaction = SimpleNamespace(user=members[user_id], guild=None, channel_id=None,
                                  channel=MagicMock(spec=discord.DMChannel))
    assert adapter._evaluate_slash_authorization(interaction)[0] is True
    assert adapter._slash_role_grant(interaction) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker, dispatched", [(_LISTED, 0), (_MEMBER, 1)])
async def test_voice_turn_after_the_speaker_is_dropped_from_the_allowlist(env, speaker, dispatched):
    adapter, _guild, _members, runner = _setup()
    adapter._voice_text_channels = {_GUILD: _CHANNEL}
    adapter._voice_sources = {_GUILD: _source(_MEMBER, True).to_dict()}
    adapter.handle_message = AsyncMock()
    runner._voice_mode, runner._session_db, runner.session_store = {}, None, MagicMock()
    env.setenv("DISCORD_ALLOWED_USERS", "777")  # out-of-process .env edit

    await runner._handle_voice_channel_input(_GUILD, speaker, "status?", adapter=adapter)

    assert adapter.handle_message.await_count == dispatched


@pytest.mark.parametrize("entry", [f"<@{_LISTED}>", f"<@!{_LISTED}>", f"user:{_LISTED}"])
def test_pasted_user_entry_admits_that_user_until_it_is_removed(env, entry):
    """The adapter reads a pasted mention or ``user:`` prefix as the bare ID; so does the gateway."""
    env.setenv("DISCORD_ALLOWED_USERS", entry)
    adapter, guild, members, runner = _setup()
    adapter._allowed_user_ids = adapter._get_allowed_users()
    assert _admit(adapter, members[_LISTED], guild=guild) == (True, False)
    source = _source(_LISTED, False)
    assert runner._is_user_authorized(source) is True
    env.setenv("DISCORD_ALLOWED_USERS", "777")  # out-of-process .env edit
    assert runner._is_user_authorized(source) is False


@pytest.mark.parametrize("platform_list, global_list", [
    ("user:*", None), ("<@*>", None), ("<@!*>", None), ("user:", None), ("<@>", None),
    (f"<@!!{_LISTED}>>", None), (f"user:user:{_LISTED}", None),
    ("777", "user:*"), ("777", f"<@{_LISTED}>"),
])
def test_only_a_listed_id_or_a_bare_wildcard_admits(env, platform_list, global_list):
    """A wrapped ``*``, an empty wrapper, a malformed wrapper or a global-list entry is no grant."""
    env.setenv("DISCORD_ALLOWED_USERS", platform_list)
    if global_list is not None:
        env.setenv("GATEWAY_ALLOWED_USERS", global_list)
    _adapter, _guild, _members, runner = _setup()
    assert runner._is_user_authorized(_source(_LISTED, False)) is False
    assert runner._is_user_authorized(_source(_MEMBER, False)) is False


@pytest.mark.parametrize("entry, expected", [("user:*", False), ("<@*>", False), (f"<@{_LISTED}>", True)])
def test_custom_config_list_admits_only_the_named_user(env, tmp_path, entry, expected):
    for var in ("DISCORD_ALLOWED_USERS", "DISCORD_ALLOWED_ROLES"):
        env.delenv(var)
    custom = tmp_path / "custom.yaml"
    extra = {"allow_from": [entry], "allowed_roles": [str(_ROLE)]}
    custom.write_text(yaml.safe_dump({"platforms": {"discord": {"enabled": True, "extra": extra}}}))
    adapter, guild, members, runner = _setup()
    adapter.config = load_gateway_config_file(str(custom)).platforms[Platform.DISCORD]
    adapter._derive_connect_gates()
    admitted, grant = _admit(adapter, members[_LISTED], guild=guild)
    assert not grant
    assert (admitted and runner._is_user_authorized(_source(_LISTED, grant))) is expected


@pytest.mark.parametrize("platform_list", ["*", f"user:{_MEMBER}, *"])
def test_bare_wildcard_in_the_discord_list_still_admits_everyone(env, platform_list):
    env.setenv("DISCORD_ALLOWED_USERS", platform_list)
    _adapter, _guild, _members, runner = _setup()
    assert runner._is_user_authorized(_source(_LISTED, False)) is True


@pytest.mark.parametrize("alias", ["*", ""])
def test_gateway_never_takes_a_wildcard_or_blank_alias_from_the_adapter(env, alias):
    env.setenv("DISCORD_ALLOWED_USERS", "<@x>")
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {Platform.DISCORD: SimpleNamespace(allowlist_user_id_alias=lambda _entry: alias)}
    assert runner._is_user_authorized(_source(_LISTED, False)) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("roles_after, dispatched", [(["9"], 0), ([str(_ROLE), "9"], 1)])
async def test_voice_turn_follows_a_role_edit_made_during_transcription(
    tmp_path, monkeypatch, roles_after, dispatched,
):
    """Intake admitted the speaker by role; config.yaml changed before the transcript came back."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for var in ("DISCORD_ALLOWED_ROLES", "DISCORD_ALLOWED_USERS", "DISCORD_ALLOW_ALL_USERS",
                "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS"):
        for name in (var, f"HERMES_BRIDGED_{var}"):  # setenv first so teardown removes bridged values
            monkeypatch.setenv(name, "")
            monkeypatch.delenv(name)

    def write(roles, age_s):
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump({"platforms": {"discord": {"enabled": True}},
                                        "discord": {"allowed_roles": roles}}), encoding="utf-8")
        stamp = time.time_ns() - age_s * 1_000_000_000
        os.utime(path, ns=(stamp, stamp))

    write([str(_ROLE)], 20)
    adapter, guild, members, runner = _setup()
    adapter.config = load_gateway_config().platforms[Platform.DISCORD]
    adapter._derive_connect_gates()
    adapter._voice_text_channels = {_GUILD: _CHANNEL}
    adapter._voice_sources = {_GUILD: _source(_MEMBER, True).to_dict()}
    adapter.handle_message = AsyncMock()
    runner._voice_mode, runner._session_db, runner.session_store = {}, None, MagicMock()
    assert adapter._is_allowed_user(str(_MEMBER), members[_MEMBER], guild=guild) is True  # intake
    write(roles_after, 10)

    await runner._handle_voice_channel_input(_GUILD, _MEMBER, "status?", adapter=adapter)

    assert adapter.handle_message.await_count == dispatched


def _resolved(adapter, allow_from):
    """The adapter after connect() resolved ``alice`` to _LISTED, with *allow_from* as its config list."""
    adapter.config = PlatformConfig(enabled=True, token="fake", extra={"allow_from": allow_from})
    adapter._derive_connect_gates()
    adapter._username_to_id = {"alice": str(_LISTED)}  # what connect()'s username resolution records
    adapter._rederive_live_gates()


def test_profile_config_username_matches_until_it_is_removed(env):
    """No env user list (a multiplexed profile's allow_from never reaches the env): the gateway reads the
    adapter's config list, where a username connect() resolved must match its holder, as on the env path."""
    env.delenv("DISCORD_ALLOWED_USERS")
    adapter, guild, members, runner = _setup()
    _resolved(adapter, ["alice"])
    assert _admit(adapter, members[_LISTED], guild=guild) == (True, False)
    assert runner._is_user_authorized(_source(_LISTED, False)) is True
    adapter.config.extra["allow_from"] = ["bob"]  # the operator drops alice
    assert runner._is_user_authorized(_source(_LISTED, False)) is False


def test_username_only_the_cleared_env_list_named_gets_no_config_grant(env):
    """The env list named alice at connect; once it is cleared the gateway reads the config list, which
    names someone else, so alice's resolved ID must not carry over."""
    env.setenv("DISCORD_ALLOWED_USERS", "alice")
    adapter, _guild, _members, runner = _setup()
    _resolved(adapter, ["bob"])
    assert runner._is_user_authorized(_source(_LISTED, False)) is True
    env.delenv("DISCORD_ALLOWED_USERS")  # out-of-process .env edit; config.yaml unchanged
    assert runner._is_user_authorized(_source(_LISTED, False)) is False
