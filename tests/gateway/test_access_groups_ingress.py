"""``gateway.access_groups`` past the profile choice: in a governed server the groups are the whole
admission (classic allowlists, bots and relay add nobody), an admitted source runs only in its
group's profile (a group change between admission and execution refuses it), internal events stop
with a pause or a withdrawn group, the session authority expects the group's profile, voice input
resolves its speaker, and the turn's access group is readable (``current_access``), also from a
``/background`` task. Without ``gateway.access_groups`` routes decide and the sender's roles, kept
off the wire, admit nobody.

Through the real ingress (``build_source``, ``_handle_message``, the session authority's provenance
check, the voice path) with config.yaml in a temporary ``HERMES_HOME``.
"""

import logging
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import hermes_yaml as yaml
from gateway import access_check, access_groups
from gateway.access_check import CheckResult
from gateway.config import GatewayConfig, Platform, PlatformConfig, load_gateway_config
from gateway.platforms.event import MessageEvent
from gateway.profile_routing import ProfileRoute
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from persistence.core.errors import AuthorityRefusal
from tests.gateway.test_access_groups import _Adapter, _fresh_log_state  # the latter is autouse

GUILD, OTHER_GUILD = "100000000000000001", "100000000000000009"
OWNER, MEMBER, STRANGER, BOT = "200000000000000002", "300000000000000003", "500000000000000005", "400000000000000004"
CHAT = "700000000000000007"
EVERYONE = GUILD

OPERATORS = {"name": "operators", "users": [OWNER], "profile": "default", "restricted": False, "admin": True}
MEMBERS = {"name": "members", "roles": [EVERYONE], "profile": "members"}


@pytest.fixture
def home(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    for name in ("members", "mods", "team_b"):
        (hermes_home / "profiles" / name).mkdir(parents=True)
        (hermes_home / "profiles" / name / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    for var in ("DISCORD_ALLOWED_USERS", "DISCORD_ALLOWED_ROLES", "DISCORD_ALLOW_ALL_USERS", "DISCORD_ALLOW_BOTS",
                "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS"):
        monkeypatch.delenv(var, raising=False)
    from hermes_cli.plugins import discover_plugins
    discover_plugins()
    served = [("default", hermes_home), ("members", hermes_home / "profiles" / "members"),
              ("mods", hermes_home / "profiles" / "mods")]
    monkeypatch.setattr(access_check, "check_restricted_profile",
                        lambda home, *, platform, groups, **_kw: CheckResult(ok=True))  # the baseline check's own tests judge it
    with patch("hermes_cli.profiles.profiles_to_serve", return_value=served):
        yield hermes_home


def _write(home, groups, *, paused=False, multiplex=True):
    server = {"paused": paused, "groups": groups}
    config = {"gateway": {"multiplex_profiles": multiplex, "access_groups": {"discord": {GUILD: server}}}}
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def _runner():
    """A runner with its real admission path; an admitted message returns ``"admitted"``."""
    runner = object.__new__(GatewayRunner)
    runner.config = load_gateway_config()
    runner.adapters, runner._profile_adapters = {}, {}
    runner.pairing_store = SimpleNamespace(is_approved=lambda *_a, **_kw: False)
    runner._primary_profile_name = "default"
    runner._startup_restore_in_progress = False
    runner._scale_to_zero_note_real_inbound = lambda: None
    runner._hm_pre_gateway_dispatch_hook = AsyncMock(side_effect=lambda event, source: event)
    runner._hm_estop_gate = lambda event, source, is_internal: "admitted"
    return runner


def _adapter(runner, platform=Platform.DISCORD):
    adapter = _Adapter.__new__(_Adapter)
    adapter.platform, adapter.gateway_runner = platform, runner
    adapter.set_owner_profile(None)
    runner.adapters[platform] = adapter
    return adapter


def _inbound(runner, user_id, *, roles=None, guild=GUILD, chat_type="group", platform=Platform.DISCORD):
    return _adapter(runner, platform).build_source(
        chat_id=CHAT, chat_type=chat_type, user_id=user_id, guild_id=guild if chat_type != "dm" else None,
        sender_role_ids=frozenset(roles) if roles is not None else None)


async def _admitted(runner, source, *, internal=False) -> bool:
    return await GatewayRunner._handle_message(runner, MessageEvent(text="hi", source=source, internal=internal)) \
        == "admitted"


def _stored(source) -> SessionSource:
    """*source* as a queued row or a session's origin restores it: no roles, no transport."""
    return SessionSource.from_dict(source.to_dict())


@pytest.mark.asyncio
async def test_classic_allowlists_admit_nobody_in_a_governed_server(home, monkeypatch):
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", STRANGER)
    monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "true")
    _write(home, [OPERATORS])
    runner = _runner()
    hand_built = SessionSource(platform=Platform.DISCORD, chat_id=CHAT, chat_type="group", scope_id=GUILD,
                               user_id=STRANGER)

    assert not await _admitted(runner, _inbound(runner, STRANGER))
    assert runner._is_user_authorized(hand_built) is False  # base: the allowlist admits
    assert runner._is_user_authorized(SessionSource(platform=Platform.DISCORD, chat_id=CHAT, chat_type="group",
                                                    scope_id=OTHER_GUILD, user_id=STRANGER)) is True
    assert await _admitted(runner, _inbound(runner, OWNER))


def test_bots_and_relayed_sources_are_refused(home, monkeypatch):
    monkeypatch.setenv("DISCORD_ALLOW_BOTS", "all")
    _write(home, [OPERATORS, MEMBERS])
    runner = _runner()
    bot = SessionSource(platform=Platform.DISCORD, chat_id=CHAT, chat_type="group", scope_id=GUILD,
                        user_id="800000000000000008", is_bot=True, sender_role_ids=frozenset({EVERYONE}))
    relayed = SessionSource(platform=Platform.DISCORD, chat_id=CHAT, chat_type="group", scope_id=GUILD,
                            user_id=OWNER, delivered_via_upstream_relay=True)

    assert runner._is_user_authorized(bot) is False  # base: allow_bots admits it
    assert runner._is_user_authorized(relayed) is False  # base: the relay grant admits it
    assert access_groups.resolve(runner, relayed).refusal == access_groups.RELAY


def test_an_anonymous_source_matches_no_group_whatever_roles_it_carries(home):
    """A copy that drops the sender (a shared channel session) keeps the roles the adapter read."""
    _write(home, [OPERATORS, MEMBERS])
    runner = _runner()
    anonymous = SessionSource(platform=Platform.DISCORD, chat_id=CHAT, chat_type="group", scope_id=GUILD,
                              profile="members", sender_role_ids=frozenset({EVERYONE}))

    assert access_groups.resolve(runner, anonymous, role_ids=anonymous.sender_role_ids).refusal == access_groups.UNMATCHED
    assert runner._is_user_authorized(anonymous) is False


@pytest.mark.asyncio
async def test_an_admitted_source_runs_only_in_its_groups_profile(home):
    _write(home, [OPERATORS, MEMBERS])
    runner = _runner()
    member = _inbound(runner, MEMBER, roles={EVERYONE})
    assert member.profile == "members" and await _admitted(runner, member)

    member.profile = "default"  # a source that claims another profile

    assert runner._is_user_authorized(member) is False


@pytest.mark.asyncio
async def test_roles_the_adapter_reported_count_only_with_its_delegation(home):
    _write(home, [OPERATORS, MEMBERS])
    runner = _runner()
    member = _inbound(runner, MEMBER, roles={EVERYONE})

    assert runner._is_user_authorized(member) is True
    # The session authority's direct-grant test: roles are the adapter's grant, re-checked fresh.
    assert runner._is_user_authorized(member, allow_adapter_delegation=False) is False
    assert runner._is_user_authorized(_inbound(runner, OWNER), allow_adapter_delegation=False) is True


@pytest.mark.asyncio
async def test_a_queued_row_runs_in_its_groups_profile_after_its_role_check(home, monkeypatch):
    """Execution restores the row without roles. Its ``reauthorize: roles`` flag asks for a fresh role
    check and grants nothing: the row runs with the roles the preflight's member lookup was admitted
    with against the groups, kept briefly for the execution that follows. A flag whose check never met
    the groups (the server was not governed then, so the classic role allowlist answered) admits no
    role group."""
    from gateway.session_context import access_source_scope
    from gateway.session_envelope import restore_native_source
    _write(home, [OPERATORS, MEMBERS])
    runner = _runner()
    member = _inbound(runner, MEMBER, roles={EVERYONE})
    clock = {"now": time.monotonic()}
    monkeypatch.setattr(access_groups, "_monotonic", lambda: clock["now"])

    def queued(source, reauthorize="roles"):
        return restore_native_source({"native_text_v1": {"source": {**source.to_dict(), "is_bot": False},
                                                         "reauthorize": reauthorize}}, runner)

    row = queued(member)
    assert row.sender_role_ids is None and not await _admitted(runner, row)  # base: admitted by its flag
    assert runner._access_group_recheck(queued(member), [EVERYONE]) is True  # the preflight's lookup
    assert await _admitted(runner, queued(member))
    with patch("gateway.run._gateway_runner_ref", lambda: runner), access_source_scope(queued(member)):
        assert access_groups.current_access().group == "members"
    assert not await _admitted(runner, queued(member, reauthorize=None))  # no role check: no role group
    clock["now"] += access_groups.CHECKED_ROLES_TTL_S
    assert not await _admitted(runner, queued(member))  # only the execution right after its lookup
    assert runner._access_group_recheck(queued(member), [EVERYONE]) is True
    _write(home, [OPERATORS, {**MEMBERS, "profile": "mods"}])
    assert not await _admitted(runner, queued(member))


@pytest.mark.asyncio
async def test_a_group_change_between_admission_and_execution_refuses(home):
    _write(home, [OPERATORS, MEMBERS])
    runner = _runner()
    member = _inbound(runner, MEMBER, roles={EVERYONE})
    queued = _stored(member)
    queued.sender_role_ids = frozenset({EVERYONE})  # the queued row's fresh member lookup
    assert runner._is_user_authorized(queued) is True

    _write(home, [OPERATORS, {**MEMBERS, "profile": "mods"}])

    assert runner._is_user_authorized(queued) is False  # base: the allowlist does not see profiles
    assert runner._is_user_authorized(member) is False
    # Without fresh roles a role member is not authorized at all (the recheck asks the connector).
    assert runner._is_user_authorized(_stored(_inbound(runner, MEMBER, roles={EVERYONE}))) is False


@pytest.mark.asyncio
@pytest.mark.parametrize(("change", "admin_runs"), [
    pytest.param({"paused": True}, True, id="server-paused"),
    pytest.param({"groups": [OPERATORS]}, True, id="group-withdrawn"),
    pytest.param({"groups": [OPERATORS, {**MEMBERS, "profile": "mods"}]}, True, id="group-moved"),
    pytest.param({"groups": [{**OPERATORS, "roles": [EVERYONE]}]}, False, id="entry-invalid"),
])
async def test_internal_events_stop_when_their_group_no_longer_runs_them(home, change, admin_runs):
    _write(home, [OPERATORS, MEMBERS])
    runner = _runner()
    member, owner = _stored(_inbound(runner, MEMBER, roles={EVERYONE})), _stored(_inbound(runner, OWNER))
    assert await _admitted(runner, member, internal=True)

    _write(home, **{"groups": [OPERATORS, MEMBERS], **change})

    assert not await _admitted(runner, member, internal=True)  # base: internal events skip every check
    assert await _admitted(runner, owner, internal=True) is admin_runs


@pytest.mark.asyncio
async def test_an_internal_event_of_a_named_user_is_judged_by_that_users_group(home):
    """Unknown roles widen the candidates only to role groups listed before the user's own group."""
    _write(home, [OPERATORS, MEMBERS])
    runner = _runner()
    owner = _stored(_inbound(runner, OWNER))
    owner.profile = "members"

    assert not await _admitted(runner, owner, internal=True)


@pytest.mark.asyncio
async def test_internal_events_stop_when_the_profile_fails_the_check(home, monkeypatch):
    _write(home, [OPERATORS, MEMBERS])
    runner = _runner()
    member = _stored(_inbound(runner, MEMBER, roles={EVERYONE}))

    monkeypatch.setattr(access_check, "check_restricted_profile",
                        lambda home, *, platform, groups, **_kw: CheckResult(ok=False, findings=("R1 config.yaml: missing",)))

    assert not await _admitted(runner, member, internal=True)


def test_the_session_authority_expects_the_groups_profile(home):
    from gateway.session_ingress_context import _runtime_profile
    _write(home, [OPERATORS, MEMBERS])
    runner = _runner()
    homes = {"default": home, "members": home / "profiles" / "members"}

    member = _inbound(runner, MEMBER, roles={EVERYONE})
    assert _runtime_profile(runner, member, None, "default", homes, False) == "members"
    assert _runtime_profile(runner, _inbound(runner, OWNER), None, "default", homes, False) == "default"
    # A stored row has no roles: its profile is expected when a group it could match runs there,
    # and its authorization (roles fetched again) decides.
    assert _runtime_profile(runner, _stored(member), None, "default", homes, False) == "members"
    stranger = _stored(member)
    stranger.profile = "mods"
    with pytest.raises(AuthorityRefusal, match="admission_conflict"):
        _runtime_profile(runner, stranger, None, "default", homes, False)
    with pytest.raises(AuthorityRefusal, match="profile_mismatch"):
        _runtime_profile(runner, _inbound(runner, STRANGER, roles=set()), None, "default", homes, False)
    # A secondary profile's own bot: routes decide, as before.
    assert _runtime_profile(runner, member, "team_b", "team_b", homes, False) == "team_b"


@pytest.mark.asyncio
async def test_a_voice_speaker_runs_through_the_resolution(home):
    from gateway.run_voice import GatewayVoiceMixin
    _write(home, [OPERATORS, {**MEMBERS, "roles": ["900000000000000009"]}])
    runner = _runner()
    runner._is_duplicate_voice_transcript = lambda *_a: False
    speakers = {int(MEMBER): SimpleNamespace(display_name="m", roles=[SimpleNamespace(id=900000000000000009)]),
                int(STRANGER): SimpleNamespace(display_name="s", roles=[SimpleNamespace(id=int(GUILD))]),
                int(OWNER): SimpleNamespace(display_name="o", roles=[]),
                # A bot holding the members role: no group names its id, so its speech runs nowhere.
                int(BOT): SimpleNamespace(display_name="b", bot=True, roles=[SimpleNamespace(id=900000000000000009)])}
    guild = SimpleNamespace(get_member=speakers.get)
    adapter = _adapter(runner)
    adapter._client = SimpleNamespace(get_guild=lambda _gid: guild, get_channel=lambda _cid: None)
    adapter._voice_text_channels = {int(GUILD): int(CHAT)}
    adapter._voice_sources = {int(GUILD): _inbound(runner, OWNER).to_dict()}  # an operator joined
    adapter.handle_message = AsyncMock()

    for speaker in (MEMBER, STRANGER, OWNER, BOT):
        await GatewayVoiceMixin._handle_voice_channel_input(runner, int(GUILD), int(speaker), "hi", adapter=adapter)

    handed = [call.args[0].source for call in adapter.handle_message.await_args_list]
    assert [(s.user_id, s.profile) for s in handed] == [(MEMBER, "members"), (OWNER, "default")]
    # A role member's admission asks for its roles fresh (base: only with a classic role list set).
    assert [s.role_authorized for s in handed] == [True, False]
    # A speaker missing from the member cache has unknown roles, not none: no role group is ruled out.
    assert GatewayVoiceMixin._voice_input_source(adapter, int(GUILD), 1, int(CHAT)).sender_role_ids is None


@pytest.mark.parametrize("platform_key, server_key, note", [
    ("Discord", GUILD, "platform key 'Discord' names no platform (did you mean 'discord'?)"),
    ("discord", GUILD + " ", f"discord server key '{GUILD} ' is not a numeric id"),
], ids=["platform-case", "server-space"])
def test_a_key_that_governs_nothing_is_named_once_and_governs_nothing(home, caplog, platform_key, server_key, note):
    """A hand-written key no message is looked up by is not read as the one probably meant: the server
    stays ungoverned, and the gateway says so once per change, not per message."""
    (home / "config.yaml").write_text(yaml.safe_dump({"gateway": {
        "multiplex_profiles": True, "access_groups": {platform_key: {server_key: {"groups": [OPERATORS]}}}}}),
        encoding="utf-8")
    runner = _runner()
    caplog.set_level(logging.WARNING, logger="gateway.access_groups")
    for _ in range(2):
        assert access_groups.source_resolution(runner, _inbound(runner, STRANGER)).governed is False
    assert access_groups.table_notes(runner) == (note,)
    assert [r.getMessage() for r in caplog.records if note in r.getMessage()] == [
        f"Access groups: {note}; those entries govern nothing"]


VIP_ROLE = "900000000000000011"
VIP = {"name": "vip", "roles": [VIP_ROLE], "profile": "mods"}


@pytest.mark.asyncio
async def test_a_users_group_behind_a_role_group_asks_for_the_roles_fresh(home):
    """Whether the sender's roles put it into the role group listed first decides its group: a sender
    admitted by the users group behind it is flagged for a fresh role check (the session authority's
    native admission ignores the adapter's roles and refused it otherwise), by message and by voice;
    a bot, which roles never admit, is not."""
    from gateway.run_voice import GatewayVoiceMixin
    listed_bot = "800000000000000008"
    _write(home, [VIP, {**OPERATORS, "users": [OWNER, listed_bot]}, MEMBERS])
    runner = _runner()
    owner = _inbound(runner, OWNER, roles={EVERYONE})
    assert access_groups.source_resolution(runner, owner).via_role is True
    assert runner._is_user_authorized_for_source(owner) is True
    # Without fresh roles the role group may still be its first match: only a role check admits it.
    assert runner._is_user_authorized_for_source(_stored(owner), allow_adapter_delegation=False) is False
    bot = SessionSource(platform=Platform.DISCORD, chat_id=CHAT, chat_type="group", scope_id=GUILD,
                        user_id=listed_bot, is_bot=True, sender_role_ids=frozenset({VIP_ROLE}))
    assert (access_groups.source_resolution(runner, bot).group.name,
            access_groups.source_resolution(runner, bot).via_role) == ("operators", False)

    runner._is_duplicate_voice_transcript = lambda *_a: False
    speakers = {int(OWNER): SimpleNamespace(display_name="o", roles=[SimpleNamespace(id=int(EVERYONE))])}
    adapter = _adapter(runner)
    adapter._client = SimpleNamespace(get_guild=lambda _gid: SimpleNamespace(get_member=speakers.get),
                                      get_channel=lambda _cid: None)
    adapter._voice_text_channels = {int(GUILD): int(CHAT)}
    adapter._voice_sources = {int(GUILD): _inbound(runner, OWNER).to_dict()}
    adapter.handle_message = AsyncMock()
    await GatewayVoiceMixin._handle_voice_channel_input(runner, int(GUILD), int(OWNER), "hi", adapter=adapter)
    handed = [call.args[0].source for call in adapter.handle_message.await_args_list]
    assert [(s.user_id, s.profile, s.role_authorized) for s in handed] == [(OWNER, "default", True)]


def test_the_turns_access_group_is_readable_while_the_turn_is_bound(home):
    from gateway.session_context import access_source_scope
    _write(home, [OPERATORS, {**MEMBERS, "fields": {"kb_memory": {"write_scope": "s1"}}}])
    runner = _runner()
    member = _inbound(runner, MEMBER, roles={EVERYONE})

    with patch("gateway.run._gateway_runner_ref", lambda: runner):
        assert access_groups.current_access() is None  # no turn bound
        with access_source_scope(member):
            access = access_groups.current_access()
        with access_source_scope(_inbound(runner, STRANGER, guild=OTHER_GUILD)):
            assert access_groups.current_access() is None  # not governed
        member.profile = "default"
        with access_source_scope(member):
            assert access_groups.current_access() is None  # not the group's profile

    assert (access.platform, access.scope_id, access.group, access.profile) == ("discord", GUILD, "members", "members")
    assert access.restricted is True and access.admin is False
    assert access.fields_for("kb_memory") == {}  # no schema registered: never passed on


def _guild_source(**kw) -> SessionSource:
    return SessionSource(platform=Platform.DISCORD, chat_id=CHAT, chat_type="group", scope_id=GUILD,
                         user_id=MEMBER, **kw)


def test_each_turn_binds_its_source_for_current_access():
    from gateway.session_context import session_access_source
    runner = object.__new__(GatewayRunner)
    source = _guild_source()
    context = SimpleNamespace(source=source, actor_user_id=MEMBER, actor_user_name="", turn_event=None,
                              session_key=f"agent:main:discord:group:{CHAT}", session_id="s1")
    tokens = runner._set_session_env(context)
    try:
        assert session_access_source() is source
    finally:
        runner._clear_session_env(tokens)
    assert session_access_source() is None


@pytest.mark.asyncio
async def test_background_agent_sees_its_chats_access_source():
    """/background builds its agent outside the turn wiring; current_access() there resolves the
    chat's source, and the binding ends with the task."""
    from gateway.hooks import HookRegistry
    from gateway.session_context import session_access_source
    runner = object.__new__(GatewayRunner)
    runner.adapters, runner._running_agents, runner._background_tasks = {}, {}, set()
    runner._session_db = runner._reasoning_config = runner._fallback_model = None
    runner._provider_routing, runner.hooks = {}, HookRegistry()
    runner.session_store = MagicMock(**{"get_model_override.return_value": None})
    adapter = MagicMock(extract_media=lambda text: ([], text), extract_images=lambda text: ([], text))
    adapter.send = AsyncMock()
    runner.adapters[Platform.DISCORD] = adapter
    seen = []

    def build_agent(**_kwargs):
        seen.append(session_access_source())
        return MagicMock(**{"run_conversation.return_value": {"final_response": "done", "messages": []}})

    source = _guild_source()
    with patch("gateway.run._resolve_runtime_agent_kwargs", return_value={"api_key": "test-key"}), \
         patch("gateway.run._load_gateway_config", return_value={}), patch("run_agent.AIAgent", side_effect=build_agent):
        await runner._run_background_task("say hello", source, "bg_test")
    assert seen == [source] and session_access_source() is None


def test_a_plugin_cannot_change_the_fields_it_is_given(home, monkeypatch):
    from hermes_cli import access_fields
    from gateway.session_context import access_source_scope
    fields = {"kb_memory": {"write_scope": "s1", "tags": ["a"]}}
    _write(home, [OPERATORS, {**MEMBERS, "fields": fields}])
    runner = _runner()
    member = _inbound(runner, MEMBER, roles={EVERYONE})
    # A schema is registered: the group's values in that namespace pass on as they are.
    monkeypatch.setattr(access_fields, "valid_namespaces", lambda values, **_kw: dict(values))

    with patch("gateway.run._gateway_runner_ref", lambda: runner), access_source_scope(member):
        given = access_groups.current_access().fields_for("kb_memory")
        with pytest.raises(TypeError):
            given["write_scope"] = "other"  # type: ignore[index]
        given["tags"].append("b")
        again = access_groups.current_access().fields_for("kb_memory")

    assert dict(again) == fields["kb_memory"]


@pytest.mark.asyncio
async def test_a_refusal_is_logged_once_per_change_not_as_an_unserved_route(home, caplog):
    _write(home, [OPERATORS])
    runner = _runner()
    caplog.set_level(logging.DEBUG)

    for _ in range(3):
        assert not await _admitted(runner, _inbound(runner, STRANGER))

    messages = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    assert sum("refusing discord server" in m for m in messages) == 1
    assert not any("unserved profile" in m for m in messages)


def _routing_adapter(routes=()):
    """A Discord adapter whose runner chooses the profile with the real ``_profile_name_for_source``."""
    runner = MagicMock(spec=GatewayRunner)
    runner.config = MagicMock(profile_routes=list(routes), _runtime_profile_homes=None, multiplex_profiles=True)
    runner._profile_name_for_source = GatewayRunner._profile_name_for_source.__get__(runner)
    runner._transport_owner = lambda _source: None
    adapter = _Adapter.__new__(_Adapter)
    adapter.platform, adapter.gateway_runner = Platform.DISCORD, runner
    return adapter


def test_an_error_resolving_the_source_rejects_it_never_running_the_bot_profile(monkeypatch):
    """``resolve`` does not raise for a server it can read; should it raise, the message is dropped."""
    def broken(*_a, **_kw):
        raise RuntimeError("table unreadable")

    monkeypatch.setattr(access_groups, "resolve", broken)
    source = _routing_adapter().build_source(chat_id=CHAT, chat_type="group", guild_id=GUILD, user_id=MEMBER)
    assert (source.profile, source.profile_route_rejected) == (None, True)


# --- invariants ---------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ungoverned_servers_dms_and_other_platforms_authorize_as_before(home, monkeypatch):
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", STRANGER)
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", STRANGER)
    _write(home, [OPERATORS])
    runner = _runner()

    for source in (_inbound(runner, STRANGER, guild=OTHER_GUILD), _inbound(runner, STRANGER, chat_type="dm"),
                   _inbound(runner, STRANGER, platform=Platform.TELEGRAM)):
        assert access_groups.authorize(runner, source) is None
        assert access_groups.admits_internal(runner, source) is True
        assert await _admitted(runner, source)
        monkeypatch.delenv("DISCORD_ALLOWED_USERS")
        monkeypatch.delenv("TELEGRAM_ALLOWED_USERS")
        assert runner._is_user_authorized(source) is False
        monkeypatch.setenv("DISCORD_ALLOWED_USERS", STRANGER)
        monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", STRANGER)


def test_without_access_groups_build_source_routes_and_keeps_roles_off_the_wire():
    route = ProfileRoute(name="dc", platform="discord", profile="coder", guild_id=GUILD, chat_id=CHAT)
    served = [("default", Path("/profiles/default")), ("coder", Path("/profiles/coder"))]
    with patch("hermes_cli.profiles.profiles_to_serve", return_value=served):
        source = _routing_adapter([route]).build_source(chat_id=CHAT, chat_type="group", guild_id=GUILD,
                                                        user_id=MEMBER, sender_role_ids=frozenset({EVERYONE}))
    assert (source.profile, source.profile_route_rejected) == ("coder", False)
    assert source.sender_role_ids == frozenset({EVERYONE})
    assert "sender_role_ids" not in source.to_dict()
    assert SessionSource.from_dict(source.to_dict()).sender_role_ids is None


def test_without_access_groups_role_ids_admit_nobody(monkeypatch):
    for var in ("DISCORD_ALLOWED_USERS", "DISCORD_ALLOWED_ROLES", "DISCORD_ALLOW_ALL_USERS",
                "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS"):
        monkeypatch.delenv(var, raising=False)
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(enabled=True)})
    runner.pairing_store = SimpleNamespace(is_approved=lambda *_a, **_kw: False)
    assert runner._is_user_authorized(_guild_source(sender_role_ids=frozenset({EVERYONE}))) is False
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", MEMBER)
    assert runner._is_user_authorized(_guild_source(sender_role_ids=frozenset({EVERYONE}))) is True


def test_a_secondary_bot_keeps_its_own_allowlist_live_and_restored(home, monkeypatch):
    from gateway.session_identity import restore_identity
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", STRANGER)
    _write(home, [OPERATORS])
    runner = _runner()
    secondary = _Adapter.__new__(_Adapter)
    secondary.platform, secondary.gateway_runner = Platform.DISCORD, runner
    secondary.set_owner_profile("team_b")
    runner._profile_adapters = {"team_b": {Platform.DISCORD: secondary}}
    live = secondary.build_source(chat_id=CHAT, chat_type="group", user_id=STRANGER, guild_id=GUILD)
    restored = SessionSource(platform=Platform.DISCORD, chat_id=CHAT, chat_type="group", scope_id=GUILD,
                             user_id=STRANGER, profile="team_b")
    restore_identity(restored, runner=runner, transport_profile="team_b")

    assert (live.profile, live.profile_route_rejected) == ("team_b", False)
    for source in (live, restored):
        assert access_groups.authorize(runner, source) is None
        assert access_groups.admits_internal(runner, source) is True
        assert runner._is_user_authorized(source) is True


@pytest.fixture
def field_registry(monkeypatch):
    """A clean plugin field registry; ``register(plugin, schema, profile)`` registers as that profile's
    plugin manager would (``ctx.register_access_fields`` names its home as the holder)."""
    from hermes_cli import access_fields
    from hermes_constants import hermes_home_key
    monkeypatch.setattr(access_fields, "_schemas", {})
    monkeypatch.setattr(access_fields, "_holders", {})

    def register(plugin, schema, profile_home):
        access_fields.register(plugin, schema, holder=hermes_home_key(profile_home))
    return register


def test_a_groups_fields_reach_plugins_only_from_a_schema_its_profile_registered(home, field_registry):
    from gateway.session_context import access_source_scope
    _write(home, [OPERATORS, {**MEMBERS, "fields": {"kb": {"tenant": "acme"}}}])
    runner = _runner()
    member = _inbound(runner, MEMBER, roles={EVERYONE})
    field_registry("kb", {"tenant": {"type": "str"}}, home / "profiles" / "mods")  # another profile's plugin

    with patch("gateway.run._gateway_runner_ref", lambda: runner), access_source_scope(member):
        assert access_groups.current_access().fields_for("kb") == {}
        field_registry("kb", {"tenant": {"type": "str"}}, home / "profiles" / "members")
        assert dict(access_groups.current_access().fields_for("kb")) == {"tenant": "acme"}


def test_an_entry_is_checked_against_the_schema_its_groups_profile_registered(home, field_registry):
    entry = {"groups": [OPERATORS, {**MEMBERS, "fields": {"kb": {"limit": "many"}}}]}
    field_registry("kb", {"limit": {"type": "int"}}, home / "profiles" / "mods")

    assert access_groups.parse_server("discord", GUILD, entry).error is None  # members registered nothing
    field_registry("kb", {"limit": {"type": "int"}}, home / "profiles" / "members")
    assert "fields.kb" in access_groups.parse_server("discord", GUILD, entry).error


def test_current_access_in_a_hook_callback_is_the_sessions_group(home, monkeypatch):
    """Through the real table and the real hook path: a plugin's ``access_group_fields`` callback,
    run off the loop for the turn's prompt, reads the group of the session it is asked for."""
    import asyncio
    from collections import OrderedDict

    from gateway import access_prompt
    from gateway.session_context import access_source_scope
    from hermes_cli import plugins
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
    manager = PluginManager()
    manager._discovered = True
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(access_prompt, "_cache", OrderedDict())
    seen = []

    def callback(**kwargs):
        access = access_groups.current_access()
        seen.append((kwargs["group"], access and (access.group, access.profile, access.scope_id)))
        return {"prompt": f"group {access.group}"}

    PluginContext(PluginManifest(name="probe", key="probe", source="user"), manager).register_hook(
        "access_group_fields", callback)
    _write(home, [OPERATORS, {**MEMBERS, "prompt": "Be brief."}])
    runner = _runner()
    member = _inbound(runner, MEMBER, roles={EVERYONE})

    with patch("gateway.run._gateway_runner_ref", lambda: runner), access_source_scope(member):
        prompt = asyncio.run(access_prompt.turn_prompt(runner, member, "agent:members:discord:group:7", "rules",
                                                       internal=False))

    assert seen == [("members", ("members", "members", GUILD))]
    assert prompt == "rules\n\nBe brief.\n\ngroup members"
