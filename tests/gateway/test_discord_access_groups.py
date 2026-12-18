"""Discord in a server governed by access groups (``gateway.access_groups``).

There a group alone admits a message, a slash command, a button click and a voice speaker, matched
with the sender's roles in that server; a bot or webhook needs a group that lists it; the classic
allowlists, pairing and ``allow_bots`` admit nobody; ``role_authorized`` asks for the fresh role
check only when a role group matched, and a queued admission's roles are fetched from Discord again
before it runs. Servers without an entry, DMs and the classic allowlists behave as before.

The adapter asks the gateway runner (``_access_group_intake``, ``_access_group_recheck``); these tests
give the runner a two-group table by replacing ``gateway.access_groups.resolve`` and ``authorize``
(the core's own tests cover the real table and its configuration). Both runner methods answer
``None`` for a server that is not governed and refuse on an error.
"""

import asyncio
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway import access_groups
from gateway.access_groups import NOT_GOVERNED, AccessGroup, Resolution
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.run import GatewayRunner
from gateway.session import SessionSource

import plugins.platforms.discord.adapter as discord_platform
from plugins.platforms.discord.adapter import DiscordAdapter

GOVERNED, OTHER = 111, 222
OPERATOR, MEMBER, STRANGER, LISTED_BOT, OTHER_BOT = 10, 20, 30, 40, 41
MEMBER_ROLE, CLASSIC_ROLE = 500, 600
OPERATORS = AccessGroup(name="operators", profile="default", users=frozenset({str(OPERATOR), str(LISTED_BOT)}),
                        restricted=False, admin=True)
MEMBERS = AccessGroup(name="members", profile="members", roles=frozenset({str(MEMBER_ROLE)}))


def _table_resolve(runner, source, *, adapter_profile=None, role_ids=None):
    """Server GOVERNED: operators by user id (bot profile), members by role; others not governed."""
    if str(source.scope_id) != str(GOVERNED):
        return NOT_GOVERNED
    if not source.user_id:
        return Resolution(governed=True, refusal=access_groups.UNMATCHED)
    if source.user_id in OPERATORS.users:
        return Resolution(governed=True, group=OPERATORS, profile=None)
    if source.is_bot:
        return Resolution(governed=True, refusal=access_groups.UNMATCHED)
    if role_ids is None:
        return Resolution(governed=True, refusal=access_groups.UNKNOWN_ROLES)
    if MEMBERS.roles & frozenset(role_ids):
        return Resolution(governed=True, group=MEMBERS, profile=MEMBERS.profile, via_role=True)
    return Resolution(governed=True, refusal=access_groups.UNMATCHED)


def _table_authorize(runner, source, *, allow_adapter_delegation=True, role_ids=None):
    if role_ids is None and allow_adapter_delegation:
        role_ids = source.sender_role_ids
    access = _table_resolve(runner, source, role_ids=role_ids)
    if not access.governed:
        return None
    return access.admitted and (access.profile or None) == (source.profile or None)


@pytest.fixture(autouse=True)
def _no_earlier_role_lookup(monkeypatch):
    """Roles a fresh member lookup admitted are kept per sender for a minute: each test starts without."""
    from collections import OrderedDict
    monkeypatch.setattr(access_groups, "_CHECKED_ROLES", OrderedDict(), raising=False)


@pytest.fixture
def table(monkeypatch):
    intakes = []
    original = GatewayRunner._access_group_intake

    def recording_intake(runner, adapter, **kwargs):
        intakes.append(kwargs)
        return original(runner, adapter, **kwargs)

    monkeypatch.setattr(access_groups, "resolve", _table_resolve)
    monkeypatch.setattr(access_groups, "authorize", _table_authorize)
    monkeypatch.setattr(GatewayRunner, "_access_group_intake", recording_intake)
    return intakes


class _Guild:
    def __init__(self, guild_id, members=None):
        self.id, self.name, self.members, self.fetched = guild_id, f"guild-{guild_id}", dict(members or {}), []
        self.fetch_error = None

    def get_member(self, uid):
        return self.members.get(uid)

    async def fetch_member(self, uid):
        self.fetched.append(uid)
        if self.fetch_error is not None:
            raise self.fetch_error
        return self.members[uid]


def _member(uid, guild, roles=()):
    return SimpleNamespace(id=uid, name=f"user{uid}", display_name=f"user{uid}", bot=False, guild=guild,
                           roles=[SimpleNamespace(id=role) for role in roles])


class _TextChannel:
    def __init__(self, guild, channel_id=700):
        self.id, self.name, self.guild, self.topic = channel_id, "general", guild, None

    def history(self, *, limit, before, after=None, oldest_first=None):
        async def _none():
            return
            yield
        return _none()


def _message(author, guild, *, msg_id=1000, webhook_id=None):
    return SimpleNamespace(
        id=msg_id, content="hello", mentions=[], attachments=[], reference=None, created_at=datetime.now(UTC),
        channel=_TextChannel(guild), author=author, guild=guild, webhook_id=webhook_id,
        type=discord_platform.discord.MessageType.default)


def _runner():
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(enabled=True)})
    return runner


_INTAKE_ADAPTER = SimpleNamespace(platform=Platform.DISCORD, _owner_profile=None)  # what the runner reads of it


@pytest.fixture
def world(monkeypatch, tmp_path):
    """A connected default-profile Discord adapter over servers GOVERNED and OTHER, wired to a runner;
    the classic allowlists admit STRANGER and CLASSIC_ROLE, and the pairing store approves everyone."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for var in ("DISCORD_ALLOWED_USERS", "DISCORD_ALLOWED_ROLES", "DISCORD_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS",
                "GATEWAY_ALLOW_ALL_USERS", "DISCORD_ALLOWED_CHANNELS", "DISCORD_IGNORED_CHANNELS",
                "DISCORD_IGNORE_NO_MENTION", "DISCORD_ALLOW_BOTS"):
        # setenv first: teardown then also removes a copy the config loader bridges in during the test.
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
    for var, value in (("DISCORD_REQUIRE_MENTION", "false"), ("DISCORD_AUTO_THREAD", "false"),
                       ("DISCORD_HISTORY_BACKFILL", "false")):
        monkeypatch.setenv(var, value)
    pairing = MagicMock()
    pairing.is_approved.return_value = True
    monkeypatch.setattr("gateway.pairing.PairingStore", lambda *_a, **_kw: pairing)
    guilds = {GOVERNED: _Guild(GOVERNED), OTHER: _Guild(OTHER)}
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake-token"))
    adapter._client = SimpleNamespace(user=SimpleNamespace(id=999, bot=True), get_guild=guilds.get)
    adapter._allowed_user_ids, adapter._allowed_role_ids = {str(STRANGER)}, {CLASSIC_ROLE}
    adapter._text_batch_delay_seconds = 0
    adapter._ready_event.set()
    adapter.handle_message = AsyncMock()
    adapter.gateway_runner = _runner()
    return SimpleNamespace(adapter=adapter, guilds=guilds)


async def _dispatched_sources(adapter, *messages):
    adapter.handle_message.reset_mock()
    for message in messages:
        await adapter._dispatch_discord_message(message)
    return [call.args[0].source for call in adapter.handle_message.await_args_list]


@pytest.mark.asyncio
async def test_member_roles_in_this_server_choose_the_group(world, table):
    guild = world.guilds[GOVERNED]
    member = guild.members[MEMBER] = _member(MEMBER, guild, roles=[MEMBER_ROLE])
    operator = guild.members[OPERATOR] = _member(OPERATOR, guild)

    sources = await _dispatched_sources(world.adapter, _message(member, guild), _message(operator, guild, msg_id=1001))

    assert [(s.user_id, s.profile, s.role_authorized, s.profile_route_rejected) for s in sources] == [
        (str(MEMBER), "members", True, False), (str(OPERATOR), None, False, False)]
    # The roles reach build_source, so the core matches the same group the intake matched.
    assert sources[0].sender_role_ids == frozenset({str(MEMBER_ROLE)})
    assert table[0] == {"scope_id": GOVERNED, "user_id": str(MEMBER), "role_ids": frozenset({str(MEMBER_ROLE)}),
                        "is_bot": False}


@pytest.mark.asyncio
async def test_classic_lists_and_pairing_admit_nobody_in_a_governed_server(world, table):
    for guild_id in (GOVERNED, OTHER):
        guild = world.guilds[guild_id]
        guild.members[STRANGER] = _member(STRANGER, guild)
        guild.members[MEMBER + 1] = _member(MEMBER + 1, guild, roles=[CLASSIC_ROLE])
    messages = {guild_id: [_message(world.guilds[guild_id].members[uid], world.guilds[guild_id], msg_id=guild_id + uid)
                           for uid in (STRANGER, MEMBER + 1)] for guild_id in (GOVERNED, OTHER)}

    assert await _dispatched_sources(world.adapter, *messages[GOVERNED]) == []
    # The same senders in a server without an entry: the allowlists admit them as before.
    admitted = await _dispatched_sources(world.adapter, *messages[OTHER])
    # ``role_authorized`` is a role's grant (upstream ``_role_grants``), not "a role allowlist exists".
    assert [(s.user_id, s.role_authorized) for s in admitted] == [(str(STRANGER), False), (str(MEMBER + 1), True)]


@pytest.mark.asyncio
async def test_roles_held_in_another_server_do_not_count(world, table):
    governed, other = world.guilds[GOVERNED], world.guilds[OTHER]
    # The author object is this user's member of the other server, which holds the members role id.
    elsewhere = _member(MEMBER, other, roles=[MEMBER_ROLE])
    assert await _dispatched_sources(world.adapter, _message(elsewhere, governed)) == []
    governed.members[MEMBER] = _member(MEMBER, governed, roles=[])
    assert await _dispatched_sources(world.adapter, _message(elsewhere, governed, msg_id=1001)) == []
    governed.members[MEMBER] = _member(MEMBER, governed, roles=[MEMBER_ROLE])
    admitted = await _dispatched_sources(world.adapter, _message(elsewhere, governed, msg_id=1002))
    assert [s.sender_role_ids for s in admitted] == [frozenset({str(MEMBER_ROLE)})]


@pytest.mark.asyncio
async def test_allow_all_and_the_channel_grant_admit_nobody_in_a_governed_server(world, table, monkeypatch):
    """With no user or role list, allow-all and an allowed channel admit everyone, and still nobody
    in a governed server: messages, slash commands and buttons."""
    import gateway.pairing
    adapter = world.adapter
    adapter._allowed_user_ids, adapter._allowed_role_ids = set(), set()
    gateway.pairing.PairingStore().is_approved.return_value = False
    adapter.set_authorization_check(lambda *_a, **_kw: True)
    channel = SimpleNamespace(send=AsyncMock(return_value=SimpleNamespace(id=1)))
    adapter._client.get_channel, adapter._client.fetch_channel = (lambda _chat_id: channel), AsyncMock()
    await adapter.send_exec_approval(chat_id="700", command="make deploy", session_key="discord:700")
    view = channel.send.call_args.kwargs["view"]
    for grant in ("DISCORD_ALLOW_ALL_USERS", "GATEWAY_ALLOW_ALL_USERS", "DISCORD_ALLOWED_CHANNELS"):
        monkeypatch.setenv(grant, "700" if grant == "DISCORD_ALLOWED_CHANNELS" else "true")
        for guild_id, admitted in ((GOVERNED, False), (OTHER, True)):
            guild = world.guilds[guild_id]
            stranger = guild.members[STRANGER] = _member(STRANGER, guild)
            message = _message(stranger, guild)
            assert adapter._discord_message_admission(message, claim=False)[0] is admitted, (grant, guild_id)
            assert adapter._evaluate_slash_authorization(_interaction(stranger, guild))[0] is admitted, (grant, guild_id)
            if grant != "DISCORD_ALLOWED_CHANNELS":  # the channel grant is not one for buttons
                assert view._check_auth(_interaction(stranger, guild)) is admitted, (grant, guild_id)
        monkeypatch.delenv(grant)


def test_a_server_without_a_guild_object_is_governed_by_its_id(world, table):
    """An interaction whose guild the client does not hold carries the guild id; that server's access
    groups still decide, with the roles of the interaction's member."""
    adapter, guild = world.adapter, world.guilds[GOVERNED]
    adapter.set_authorization_check(lambda *_a, **_kw: True)
    member, stranger = _member(MEMBER, guild, roles=[MEMBER_ROLE]), _member(STRANGER, guild)
    for user, admitted in ((member, True), (stranger, False)):
        interaction = _interaction(user, guild)
        interaction.guild = None
        assert adapter._evaluate_slash_authorization(interaction)[0] is admitted
        assert adapter._component_access(interaction) is admitted
    interaction = _interaction(member, guild)
    interaction.guild = None
    assert adapter._slash_role_grant(interaction) is True
    assert adapter._interaction_role_ids(interaction) == frozenset({str(MEMBER_ROLE)})


@pytest.mark.parametrize("governed, expected", [(True, [(str(LISTED_BOT), True)]),
                                                (False, [(str(LISTED_BOT), True), (str(OTHER_BOT), True),
                                                         ("4242", True)])])
def test_bots_and_webhooks_need_a_group_that_lists_them(world, table, monkeypatch, governed, expected):
    monkeypatch.setenv("DISCORD_ALLOW_BOTS", "all")
    world.adapter._discord_bots_require_inline_mention = lambda: False
    guild = world.guilds[GOVERNED if governed else OTHER]
    listed = SimpleNamespace(id=LISTED_BOT, bot=True, roles=[], guild=guild)
    unlisted = SimpleNamespace(id=OTHER_BOT, bot=True, roles=[], guild=guild)
    webhook = SimpleNamespace(id=4242, bot=False)
    messages = [_message(listed, guild, msg_id=1), _message(unlisted, guild, msg_id=2),
                _message(webhook, guild, msg_id=3, webhook_id=4242)]

    verdicts = [(str(m.author.id), world.adapter._discord_message_admission(m, claim=False)[0]) for m in messages]

    assert [v for v in verdicts if v[1]] == expected
    assert all(intake["is_bot"] is True and intake["role_ids"] is None for intake in table)


@pytest.mark.asyncio
async def test_a_listed_bot_reaches_the_core_without_roles(world, table, monkeypatch):
    """The core matches the bot by its user id, as the intake did; roles it holds do not travel along."""
    monkeypatch.setenv("DISCORD_ALLOW_BOTS", "all")
    world.adapter._discord_bots_require_inline_mention = lambda: False
    guild = world.guilds[GOVERNED]
    bot = SimpleNamespace(id=LISTED_BOT, name="b", display_name="b", bot=True, guild=guild,
                          roles=[SimpleNamespace(id=MEMBER_ROLE)])
    sources = await _dispatched_sources(world.adapter, _message(bot, guild))
    assert [(s.user_id, s.is_bot, s.sender_role_ids, s.profile_route_rejected) for s in sources] == [
        (str(LISTED_BOT), True, None, False)]


def test_errors_refuse_at_intake_and_recheck(monkeypatch):
    def boom(*_a, **_kw):
        raise RuntimeError("table unreadable")

    monkeypatch.setattr(access_groups, "resolve", boom)
    monkeypatch.setattr(access_groups, "authorize", boom)
    runner = _runner()
    assert runner._access_group_intake(_INTAKE_ADAPTER, scope_id=GOVERNED, user_id=MEMBER) == (False, False)
    assert runner._access_group_recheck(_queued_source(), [MEMBER_ROLE]) is False
    monkeypatch.setattr(access_groups, "resolve", lambda *_a, **_kw: None)
    assert runner._access_group_intake(_INTAKE_ADAPTER, scope_id=GOVERNED, user_id=MEMBER) == (False, False)


def test_role_authorized_asks_for_the_recheck_only_when_a_role_group_matched(world, table):
    guild = world.guilds[GOVERNED]
    operator = guild.members[OPERATOR] = _member(OPERATOR, guild, roles=[CLASSIC_ROLE])
    member = guild.members[MEMBER] = _member(MEMBER, guild, roles=[MEMBER_ROLE])
    # A role allowlist is set, so outside a governed server every admitted human carries the flag.
    assert world.adapter._discord_message_admission(_message(operator, guild), claim=False) == (True, False)
    assert world.adapter._discord_message_admission(_message(member, guild, msg_id=2), claim=False) == (True, True)


def _interaction(user, guild, channel=None):
    channel = channel or _TextChannel(guild)
    return SimpleNamespace(user=user, guild=guild, guild_id=guild.id, channel=channel, channel_id=channel.id)


@pytest.mark.asyncio
async def test_slash_commands_and_slash_threads_admit_by_group_with_the_actors_roles(world, table):
    adapter, guild, other = world.adapter, world.guilds[GOVERNED], world.guilds[OTHER]
    member = guild.members[MEMBER] = _member(MEMBER, guild, roles=[MEMBER_ROLE])
    stranger = _member(STRANGER, guild, roles=[CLASSIC_ROLE])

    assert adapter._evaluate_slash_authorization(_interaction(member, guild)) == (True, None)
    assert adapter._evaluate_slash_authorization(_interaction(stranger, guild))[0] is False
    assert adapter._evaluate_slash_authorization(_interaction(_member(STRANGER, other), other)) == (True, None)
    source = adapter._build_slash_event(_interaction(member, guild), "/status").source
    assert (source.profile, source.role_authorized, source.sender_role_ids) == (
        "members", True, frozenset({str(MEMBER_ROLE)}))
    # A role allowlist is set; an operator matched by user id still asks for no role re-check.
    operator = guild.members[OPERATOR] = _member(OPERATOR, guild, roles=[CLASSIC_ROLE])
    source = adapter._build_slash_event(_interaction(operator, guild), "/status").source
    assert (source.profile, source.role_authorized) == (None, False)
    thread = SimpleNamespace(id=801, name="topic", parent_id=700, parent=None, guild=guild, topic=None)
    await adapter._dispatch_thread_session(_interaction(member, guild), thread, "start")
    source = adapter.handle_message.await_args.args[0].source
    assert (source.profile, source.role_authorized, source.sender_role_ids) == (
        "members", True, frozenset({str(MEMBER_ROLE)}))


@pytest.mark.asyncio
async def test_a_button_in_a_governed_server_needs_a_group(world, table):
    adapter, guild, other = world.adapter, world.guilds[GOVERNED], world.guilds[OTHER]
    adapter.set_authorization_check(lambda *_a, **_kw: True)
    channel = SimpleNamespace(send=AsyncMock(return_value=SimpleNamespace(id=1)))
    adapter._client.get_channel, adapter._client.fetch_channel = (lambda _chat_id: channel), AsyncMock()
    result = await adapter.send_exec_approval(chat_id="700", command="make deploy", session_key="discord:700")
    assert result.success is True
    view = channel.send.call_args.kwargs["view"]

    member = _member(MEMBER, guild, roles=[MEMBER_ROLE])
    assert view._check_auth(_interaction(member, guild)) is True
    for stranger in (_member(STRANGER, guild), _member(MEMBER + 1, guild, roles=[CLASSIC_ROLE])):
        assert view._check_auth(_interaction(stranger, guild)) is False
    # Outside a governed server the allowlists still decide the same clickers.
    assert view._check_auth(_interaction(_member(STRANGER, other), other)) is True
    assert view._check_auth(_interaction(_member(MEMBER + 1, other, roles=[CLASSIC_ROLE]), other)) is True


def test_a_voice_speaker_in_a_governed_server_is_admitted_by_group(world, table):
    """The listen loop's check: no author object, the speaker's roles come from this server's cache."""
    adapter, guild = world.adapter, world.guilds[GOVERNED]
    guild.members[MEMBER] = _member(MEMBER, guild, roles=[MEMBER_ROLE])
    guild.members[STRANGER] = _member(STRANGER, guild, roles=[CLASSIC_ROLE])
    assert adapter._is_allowed_user(str(MEMBER), guild=guild, is_dm=False) is True
    assert adapter._is_allowed_user(str(STRANGER), guild=guild, is_dm=False) is False
    assert adapter._is_allowed_user(str(STRANGER), guild=world.guilds[OTHER], is_dm=False) is True


class _Speakers:
    """A voice receiver whose speakers all finished an utterance; each one's audio is as long as its id."""

    def __init__(self, *speakers):
        self._running, self.speakers = True, speakers

    def check_silence(self):
        self._running = False
        return [(uid, b"\x00" * uid) for uid in self.speakers]

    flush_pending = drain_pending = check_silence

    def stop(self):
        self._running = False


@pytest.mark.asyncio
@pytest.mark.parametrize("drain", ["listen", "leave", "realtime"])
async def test_a_bot_speaking_in_voice_is_admitted_only_by_a_group_listing_it(world, table, drain):
    """A voice speaker brings no message to classify: the server's member cache says whether it is a bot,
    and a bot is matched by its user id alone, as its messages are, never by a role it holds. The listen
    loop, the flush on leaving and the realtime microphone admit the same speakers."""
    adapter, guild = world.adapter, world.guilds[GOVERNED]
    guild.members[MEMBER] = _member(MEMBER, guild, roles=[MEMBER_ROLE])
    for uid in (LISTED_BOT, OTHER_BOT):
        guild.members[uid] = SimpleNamespace(**{**vars(_member(uid, guild, roles=[MEMBER_ROLE])), "bot": True})
    receiver = _Speakers(MEMBER, OTHER_BOT, LISTED_BOT)
    adapter._voice_receivers[GOVERNED], adapter._voice_text_channels[GOVERNED] = receiver, 700
    adapter._process_voice_input, adapter._reset_voice_timeout = AsyncMock(), MagicMock()
    fed = []
    if drain == "listen":
        await adapter._voice_listen_loop(GOVERNED)
    elif drain == "leave":
        await adapter.leave_voice_channel(GOVERNED)
    else:
        adapter.voice_call_transport._mics[GOVERNED] = SimpleNamespace(feed=fed.extend)
        adapter.voice_call_transport.feed(GOVERNED, receiver)

    admitted = [len(pcm) for pcm in fed] or [call.args[1] for call in adapter._process_voice_input.await_args_list]
    assert admitted == [MEMBER, LISTED_BOT]


def test_a_spoken_turn_is_a_bots_only_in_a_governed_server(world, table):
    """The source a bot's utterance runs under says it is a bot where access groups govern the server, so
    the core and the session authority match it by its id; elsewhere spoken turns stay as they were."""
    adapter = world.adapter
    adapter._client.get_channel = lambda _channel_id: None
    for guild in world.guilds.values():
        guild.members[OTHER_BOT] = SimpleNamespace(**{**vars(_member(OTHER_BOT, guild, roles=[MEMBER_ROLE])),
                                                      "bot": True})
        guild.members[MEMBER] = _member(MEMBER, guild, roles=[MEMBER_ROLE])

    flags = {(guild_id, uid): GatewayRunner._voice_input_source(adapter, guild_id, uid, 700).is_bot
             for guild_id in (GOVERNED, OTHER) for uid in (OTHER_BOT, MEMBER)}

    assert flags == {(GOVERNED, OTHER_BOT): True, (GOVERNED, MEMBER): False,
                     (OTHER, OTHER_BOT): False, (OTHER, MEMBER): False}


def test_a_platform_event_carries_the_actors_roles_in_this_server(world, table):
    guild = world.guilds[GOVERNED]
    guild.members[MEMBER] = _member(MEMBER, guild, roles=[MEMBER_ROLE])
    source = world.adapter._source_for_platform_event(chat_id="700", user_id=str(MEMBER), user_name=None,
                                                      thread_id=None, guild_id=str(GOVERNED), message_id="5")
    assert (source.profile, source.profile_route_rejected, source.sender_role_ids) == (
        "members", False, frozenset({str(MEMBER_ROLE)}))


@pytest.fixture
def http_exception(monkeypatch):
    error = type("HTTPException", (Exception,), {})
    monkeypatch.setattr(sys.modules["discord"], "HTTPException", error, raising=False)
    return error


def _queued_source(profile="members"):
    """A queued admission's source after a restart: from storage, so without the sender's roles."""
    source = SessionSource.from_dict({"platform": "discord", "chat_id": "700", "chat_type": "group",
                                      "user_id": str(MEMBER), "scope_id": str(GOVERNED), "profile": profile})
    source.role_authorized = True
    return source


def test_a_queued_admission_runs_only_while_discord_still_reports_the_role(world, table, http_exception):
    adapter, guild = world.adapter, world.guilds[GOVERNED]
    member = guild.members[MEMBER] = _member(MEMBER, guild, roles=[MEMBER_ROLE, CLASSIC_ROLE])
    guild.get_member = lambda _uid: pytest.fail("the cache is not a fresh membership check")

    source = _queued_source()
    assert asyncio.run(adapter.reauthorize_native_roles(source)) is True
    # Later resolutions of this admission see the roles Discord just reported.
    assert source.sender_role_ids == frozenset({str(MEMBER_ROLE), str(CLASSIC_ROLE)})
    member.roles = [SimpleNamespace(id=CLASSIC_ROLE)]  # the members role was taken away
    assert asyncio.run(adapter.reauthorize_native_roles(_queued_source())) is False
    member.roles = [SimpleNamespace(id=MEMBER_ROLE)]
    assert asyncio.run(adapter.reauthorize_native_roles(_queued_source(profile="default"))) is False
    # An answer about another member, or this member of another server, proves nothing here.
    for stray in (_member(MEMBER + 1, guild, roles=[MEMBER_ROLE]), _member(MEMBER, world.guilds[OTHER], [MEMBER_ROLE])):
        guild.members[MEMBER] = stray
        assert asyncio.run(adapter.reauthorize_native_roles(_queued_source())) is False
    guild.fetch_error = http_exception("Unknown Member")  # the member left the server
    assert asyncio.run(adapter.reauthorize_native_roles(_queued_source())) is False
    assert guild.fetched == [MEMBER] * 6


def test_a_client_replaced_during_the_role_fetch_proves_nothing(world, table):
    """A reconnect while ``fetch_member`` is awaited: the answer came from the old client."""
    adapter, guild = world.adapter, world.guilds[GOVERNED]
    guild.members[MEMBER] = _member(MEMBER, guild, roles=[MEMBER_ROLE])
    fetch = guild.fetch_member

    async def reconnecting(uid):
        adapter._client = SimpleNamespace(user=adapter._client.user, get_guild=world.guilds.get)
        return await fetch(uid)

    assert asyncio.run(adapter.reauthorize_native_roles(_queued_source())) is True
    guild.fetch_member = reconnecting
    assert asyncio.run(adapter.reauthorize_native_roles(_queued_source())) is False


def test_a_queued_admission_in_a_governed_server_ignores_the_role_allowlist(world, table, tmp_path):
    (tmp_path / "config.yaml").write_text(
        f"platforms:\n  discord:\n    enabled: true\n    allowed_roles: ['{CLASSIC_ROLE}']\n", encoding="utf-8")
    guild = world.guilds[GOVERNED]
    guild.members[MEMBER] = _member(MEMBER, guild, roles=[CLASSIC_ROLE])
    assert asyncio.run(world.adapter.reauthorize_native_roles(_queued_source())) is False
    other = world.guilds[OTHER]
    other.members[MEMBER] = _member(MEMBER, other, roles=[CLASSIC_ROLE])
    source = _queued_source()
    source.scope_id = source.guild_id = str(OTHER)
    assert asyncio.run(world.adapter.reauthorize_native_roles(source)) is True
    # The runner is asked whether the server is governed before any fetch: one fetch, today's.
    assert other.fetched == [MEMBER]


# ── Invariants: without a governed server, and with a runner that gives no answer, as before ─────


@pytest.mark.parametrize("runner", [None, "mock", "stub"])
def test_without_a_governed_server_the_allowlists_decide_as_before(world, runner):
    """No runner, a test's mock runner, and the runner with no server entry: today's allowlists."""
    import gateway.pairing
    adapter, guild = world.adapter, world.guilds[GOVERNED]
    adapter.gateway_runner = {None: None, "mock": MagicMock(), "stub": _runner()}[runner]
    gateway.pairing.PairingStore().is_approved.return_value = False
    stranger = guild.members[STRANGER] = _member(STRANGER, guild)
    holder = guild.members[MEMBER + 1] = _member(MEMBER + 1, guild, roles=[CLASSIC_ROLE])
    member = guild.members[MEMBER] = _member(MEMBER, guild, roles=[MEMBER_ROLE])
    assert adapter._discord_message_admission(_message(stranger, guild), claim=False) == (True, False)
    assert adapter._discord_message_admission(_message(holder, guild, msg_id=2), claim=False) == (True, True)
    assert adapter._discord_message_admission(_message(member, guild, msg_id=3), claim=False) == (False, False)
    assert adapter._is_allowed_user(str(MEMBER), guild=guild, is_dm=False) is False
    interaction = _interaction(stranger, guild)
    assert adapter._evaluate_slash_authorization(interaction) == (True, None)
    assert adapter._slash_role_grant(interaction) is False  # admitted by its user id, not by a role
    assert adapter._slash_role_grant(_interaction(holder, guild)) is True
    # Pairing stays a grant of its own there.
    gateway.pairing.PairingStore().is_approved.return_value = True
    assert adapter._discord_message_admission(_message(member, guild, msg_id=4), claim=False) == (True, False)


def test_an_ungoverned_server_leaves_intake_and_recheck_to_the_adapter():
    """Without a table the runner answers neither: the adapter's own allowlist and role check decide."""
    runner = _runner()
    assert runner._access_group_intake(_INTAKE_ADAPTER, scope_id=GOVERNED, user_id=MEMBER,
                                       role_ids=[MEMBER_ROLE]) is None
    assert runner._access_group_recheck(_queued_source(), [MEMBER_ROLE]) is None


def test_a_dm_is_never_governed(world, table, monkeypatch):
    """Direct messages keep the user-id-only path (roles need ``dm_role_auth_guild``)."""
    monkeypatch.setattr(discord_platform.discord, "DMChannel", type("DMChannel", (), {}), raising=False)
    dm_channel = discord_platform.discord.DMChannel()
    dm_channel.id = 900
    author = SimpleNamespace(id=STRANGER, name="s", display_name="s", bot=False)
    message = SimpleNamespace(id=5, content="hi", mentions=[], attachments=[], reference=None,
                              created_at=datetime.now(UTC), channel=dm_channel, author=author, guild=None,
                              webhook_id=None, type=discord_platform.discord.MessageType.default)
    assert world.adapter._discord_message_admission(message, claim=False) == (True, False)
    assert table == []


def test_an_ungoverned_queued_admission_keeps_the_role_allowlist_check(world, table, tmp_path):
    (tmp_path / "config.yaml").write_text(
        f"platforms:\n  discord:\n    enabled: true\n    allowed_roles: ['{CLASSIC_ROLE}']\n", encoding="utf-8")
    other = world.guilds[OTHER]
    other.members[MEMBER] = _member(MEMBER, other, roles=[CLASSIC_ROLE])
    source = _queued_source()
    source.scope_id = source.guild_id = str(OTHER)
    world.adapter.gateway_runner = MagicMock()  # a test's mock runner answers nothing
    assert asyncio.run(world.adapter.reauthorize_native_roles(source)) is True
    assert source.sender_role_ids is None and other.fetched == [MEMBER]
    # Without a role allowlist nothing is fetched, as before.
    (tmp_path / "config.yaml").write_text("platforms:\n  discord:\n    enabled: true\n", encoding="utf-8")
    world.adapter.gateway_runner = _runner()
    assert asyncio.run(world.adapter.reauthorize_native_roles(source)) is False
    assert other.fetched == [MEMBER]


def test_discord_registers_the_access_group_seam_in_a_fresh_process(tmp_path):
    """Registration happens at plugin discovery, once per process: read it from a fresh interpreter."""
    from tests.fixtures.child_env import hermes_child_env
    repo = Path(__file__).resolve().parents[2]
    env = hermes_child_env(("PATH", "SYSTEMROOT", "LANG", "TZ"))
    env.update(HOME=str(tmp_path), USERPROFILE=str(tmp_path), HERMES_HOME=str(tmp_path / "hermes"),
               PYTHONPATH=str(repo))
    (tmp_path / "hermes").mkdir()
    probe = ("import json; from hermes_cli.plugins import discover_plugins; discover_plugins(); "
             "from gateway.platform_registry import platform_registry; e = platform_registry.get('discord'); "
             "print(json.dumps([e.access_groups, e.restricted_profile_values]))")
    result = subprocess.run([sys.executable, "-c", probe], cwd=tmp_path, env=env, stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == [True, {"discord.history_backfill": False}]


@pytest.mark.asyncio
async def test_through_the_real_table_a_role_member_runs_in_its_groups_profile(world, monkeypatch, tmp_path):
    """Intake and core with the table read from config.yaml (no patched resolution): a role member of
    the governed server runs in its group's profile, a sender no group names is refused."""
    import hermes_yaml as yaml
    from unittest.mock import patch

    from gateway import access_check
    from gateway.access_check import CheckResult
    from gateway.config import load_gateway_config
    from hermes_cli.plugins import discover_plugins
    discover_plugins()  # Discord's registry entry declares the access-group seam
    monkeypatch.setattr(access_check, "check_restricted_profile",  # its own tests judge the baseline check
                        lambda home, *, platform, groups, **_kw: CheckResult(ok=True))
    monkeypatch.setattr(access_groups, "SIGNATURE_INTERVAL_S", 0.0, raising=False)
    groups = [{"name": "operators", "users": [str(OPERATOR)], "profile": "default", "restricted": False, "admin": True},
              {"name": "members", "roles": [str(MEMBER_ROLE)], "profile": "members"}]
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"gateway": {
        "multiplex_profiles": True, "access_groups": {"discord": {str(GOVERNED): {"groups": groups}}}}}), encoding="utf-8")
    served = [("default", tmp_path), ("members", tmp_path / "profiles" / "members")]
    guild = world.guilds[GOVERNED]
    member = guild.members[MEMBER] = _member(MEMBER, guild, roles=[MEMBER_ROLE])
    stranger = guild.members[STRANGER] = _member(STRANGER, guild, roles=[CLASSIC_ROLE])

    with patch("hermes_cli.profiles.profiles_to_serve", return_value=served):
        runner = world.adapter.gateway_runner
        runner.config = load_gateway_config()
        runner.adapters, runner._profile_adapters = {Platform.DISCORD: world.adapter}, {}
        runner._primary_profile_name = "default"
        sources = await _dispatched_sources(world.adapter, _message(member, guild),
                                            _message(stranger, guild, msg_id=1001))

    assert [(s.user_id, s.profile, s.role_authorized, s.profile_route_rejected) for s in sources] == [
        (str(MEMBER), "members", True, False)]


def test_a_users_group_behind_a_role_group_is_admitted_with_roles_fetched_fresh(world, monkeypatch, tmp_path,
                                                                                http_exception):
    """A sender listed in a users group behind a role group: the message flags it for a fresh role
    check, and a queued row (restored after a restart, without roles) runs exactly while the roles
    Discord reports now leave the users group its first match."""
    import hermes_yaml as yaml
    from unittest.mock import patch

    from gateway import access_check
    from gateway.access_check import CheckResult
    from gateway.config import load_gateway_config
    from hermes_cli.plugins import discover_plugins
    discover_plugins()  # Discord's registry entry declares the access-group seam
    monkeypatch.setattr(access_check, "check_restricted_profile",  # its own tests judge the baseline check
                        lambda home, *, platform, groups, **_kw: CheckResult(ok=True))
    monkeypatch.setattr(access_groups, "SIGNATURE_INTERVAL_S", 0.0, raising=False)
    groups = [{"name": "members", "roles": [str(MEMBER_ROLE)], "profile": "members"},
              {"name": "operators", "users": [str(OPERATOR)], "profile": "default", "restricted": False, "admin": True}]
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"gateway": {
        "multiplex_profiles": True, "access_groups": {"discord": {str(GOVERNED): {"groups": groups}}}}}), encoding="utf-8")
    served = [("default", tmp_path), ("members", tmp_path / "profiles" / "members")]
    guild = world.guilds[GOVERNED]
    operator = guild.members[OPERATOR] = _member(OPERATOR, guild, roles=[CLASSIC_ROLE])

    def queued():
        source = SessionSource.from_dict({"platform": "discord", "chat_id": "700", "chat_type": "group",
                                          "user_id": str(OPERATOR), "scope_id": str(GOVERNED), "profile": "default"})
        source.role_authorized = True
        return source

    with patch("hermes_cli.profiles.profiles_to_serve", return_value=served):
        runner = world.adapter.gateway_runner
        runner.config = load_gateway_config()
        runner.adapters, runner._profile_adapters = {Platform.DISCORD: world.adapter}, {}
        runner._primary_profile_name = "default"
        sources = asyncio.run(_dispatched_sources(world.adapter, _message(operator, guild)))
        row = queued()
        fresh = asyncio.run(world.adapter.reauthorize_native_roles(row))
        admitted = runner._is_user_authorized_for_source(row)
        operator.roles = [SimpleNamespace(id=MEMBER_ROLE)]  # the role group now matches first
        moved = asyncio.run(world.adapter.reauthorize_native_roles(queued()))

    assert [(s.user_id, s.profile, s.role_authorized) for s in sources] == [(str(OPERATOR), "default", True)]
    assert (fresh, admitted, row.sender_role_ids) == (True, True, frozenset({str(CLASSIC_ROLE)}))
    assert moved is False
    assert guild.fetched == [OPERATOR, OPERATOR]


@pytest.mark.asyncio
@pytest.mark.usefixtures("authority_cwd_in_tmp", "http_exception")
@pytest.mark.parametrize("fetched_roles, runs", [([CLASSIC_ROLE], True), ([CLASSIC_ROLE, MEMBER_ROLE], False)],
                         ids=["role-group-does-not-match", "role-group-matches"])
async def test_the_session_authority_runs_a_users_group_sender_by_the_roles_discord_reports_now(
        world, monkeypatch, tmp_path, fetched_roles, runs):
    """Through the real runner and session authority, without multiplexing: a sender listed in a users
    group of the bot's own profile behind a role group is flagged at intake, and the authority's native
    admission fetches its roles from Discord. The turn runs only while those roles leave the role group
    unmatched; matched, the role group decides, and its profile is not served here, so it refuses."""
    import hermes_yaml as yaml
    from gateway.platforms.base import SendResult
    from gateway.session_authority import initialize_session_authority
    from gateway.session_ingress import executing_admission
    from hermes_cli.plugins import discover_plugins
    from persistence.core.errors import AuthorityRefusal
    from tests.waiting import async_wait_until
    discover_plugins()  # Discord's registry entry declares the access-group seam
    monkeypatch.setattr(access_groups, "SIGNATURE_INTERVAL_S", 0.0, raising=False)
    groups = [{"name": "vip", "roles": [str(MEMBER_ROLE)], "profile": "mods"},
              {"name": "operators", "users": [str(OPERATOR)], "profile": "default", "restricted": False, "admin": True}]
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"gateway": {"access_groups": {"discord": {
        str(GOVERNED): {"groups": groups}}}}}), encoding="utf-8")
    adapter, guild = world.adapter, world.guilds[GOVERNED]
    del adapter.handle_message  # the adapter's own intake hands the message to the runner
    runner = GatewayRunner(GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(enabled=True)}))
    adapter.gateway_runner, runner.adapters = runner, {Platform.DISCORD: adapter}
    monkeypatch.setattr(adapter, "send", AsyncMock(return_value=SendResult(success=True, message_id="s1")))
    monkeypatch.setattr(runner, "_read_user_config", dict)
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    runner._wire_adapter_handlers(adapter)
    admissions, turns, admit = [], [], authority._admit_native

    async def recorded(event, fence=None, *rest):  # the authority's own answer, passed on unchanged
        try:
            admitted = await admit(event, fence, *rest)
        except AuthorityRefusal as refusal:
            admissions.append(refusal.reason)
            raise
        admissions.append("admitted")
        return admitted

    async def turn(event, source, quick_key, run_generation):  # the turn body; its admission is real
        turns.append((source.user_id, source.profile, executing_admission.get()))
        return "done"

    monkeypatch.setattr(authority, "_admit_native", recorded)
    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    author = _member(OPERATOR, guild, roles=[CLASSIC_ROLE])  # the roles the message arrives with
    guild.members[OPERATOR] = _member(OPERATOR, guild, roles=fetched_roles)  # what fetch_member reports

    await adapter._dispatch_discord_message(_message(author, guild))
    await async_wait_until(lambda: turns if runs else admissions, timeout=15, what="the authority's answer")

    if runs:  # roles fetched at admission and again before the queued turn runs
        assert (admissions, turns, guild.fetched) == (["admitted"], [(str(OPERATOR), None, True)], [OPERATOR] * 2)
    else:
        assert (admissions, turns, guild.fetched) == (["permission_denied"], [], [OPERATOR])


@pytest.mark.asyncio
@pytest.mark.usefixtures("authority_cwd_in_tmp", "http_exception")
async def test_a_queued_row_whose_server_becomes_governed_during_its_role_check_does_not_run(
        world, monkeypatch, tmp_path):
    """A message admitted by the classic role allowlist while its server had no entry: the server gets
    one, with a role group in the row's stored profile that does not list the sender's role, while the
    session authority fetches the sender's roles before the queued turn (the check began as an ungoverned
    server's). The turn does not run: the classic allowlist's answer admits nobody into a governed server."""
    import hermes_yaml as yaml
    from gateway import access_check
    from gateway.access_check import CheckResult
    from gateway.platforms.base import SendResult
    from gateway.session_authority import initialize_session_authority
    from hermes_cli.plugins import discover_plugins
    from persistence.core.errors import AuthorityRefusal
    from tests.waiting import async_wait_until
    discover_plugins()  # Discord's registry entry declares the access-group seam
    monkeypatch.setattr(access_groups, "SIGNATURE_INTERVAL_S", 0.0, raising=False)
    monkeypatch.setattr(access_check, "check_restricted_profile",  # its own tests judge the baseline check
                        lambda home, *, platform, groups, **_kw: CheckResult(ok=True))
    pairing = MagicMock()
    pairing.is_approved.return_value = False  # only the role allowlist admits the sender here
    monkeypatch.setattr("gateway.pairing.PairingStore", lambda *_a, **_kw: pairing)
    classic = {"platforms": {"discord": {"enabled": True, "allowed_roles": [str(CLASSIC_ROLE)]}}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(classic), encoding="utf-8")
    adapter, guild = world.adapter, world.guilds[GOVERNED]
    del adapter.handle_message  # the adapter's own intake hands the message to the runner
    runner = GatewayRunner(GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(enabled=True)}))
    adapter.gateway_runner, runner.adapters = runner, {Platform.DISCORD: adapter}
    monkeypatch.setattr(adapter, "send", AsyncMock(return_value=SendResult(success=True, message_id="s1")))
    monkeypatch.setattr(runner, "_read_user_config", dict)
    await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    runner._wire_adapter_handlers(adapter)
    turns, refusals = [], []

    async def turn(event, source, quick_key, run_generation):
        turns.append((source.user_id, source.profile))
        return "done"

    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    member = guild.members[MEMBER] = _member(MEMBER, guild, roles=[CLASSIC_ROLE])
    fetch = guild.fetch_member

    async def fetch_and_govern(uid):  # the operator adds the entry during the queued row's role fetch
        found = await fetch(uid)
        if len(guild.fetched) == 2:
            groups = [{"name": "operators", "users": [str(OPERATOR)], "profile": "default", "restricted": False,
                       "admin": True},
                      {"name": "members", "roles": [str(MEMBER_ROLE)], "profile": "default"}]
            (tmp_path / "config.yaml").write_text(yaml.safe_dump({**classic, "gateway": {"access_groups": {
                "discord": {str(GOVERNED): {"groups": groups}}}}}), encoding="utf-8")
        return found

    guild.fetch_member = fetch_and_govern
    from gateway import session_envelope
    check = session_envelope.check_native_route

    async def recorded(*args, **kwargs):  # the authority's preflight, its answer passed on unchanged
        try:
            return await check(*args, **kwargs)
        except AuthorityRefusal as refusal:
            refusals.append(refusal.reason)
            raise

    monkeypatch.setattr(session_envelope, "check_native_route", recorded)
    await adapter._dispatch_discord_message(_message(member, guild))
    await async_wait_until(lambda: turns or refusals, timeout=15, what="the queued turn or its refusal")

    assert guild.fetched == [MEMBER, MEMBER]  # at admission, ungoverned, and before the queued turn
    assert (turns, refusals) == ([], ["permission_denied"])  # base: the turn ran in the bot's profile
