"""Commands, skill commands and approval prompts in a server ``gateway.access_groups`` governs.

Slash gating is always on there (the server's admin groups and the bot's owners are admins, everyone
else keeps the /help, /whoami floor, even with an empty ``allow_admin_from``), a restricted group runs
no skill or bundle command (idle and mid-run), and an approval prompt answers to its requester, the
server's admins and the bot's owners, never to anyone admitted; a restricted group's requester may
only deny. The group core has its own tests (``test_access_groups.py``), so most tests here patch its
``source_resolution``, ``server_policy``, ``current_access`` and ``bot_owner_ids`` with one table: a
governed Discord server with an ``operators`` admin group and a restricted ``members`` role group, and
the bot's owner. The tests at the end
read their table from config.yaml through the real core.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway import access_groups
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource, build_session_key
from tests.gateway.test_approval_requester_binding import DEFAULT, write_approvers
from tests.gateway.test_messaging_slash_command_fifo import _skill
from tests.gateway.test_slash_access_dispatch import _make_runner
from tests.waiting import async_wait_until

GUILD, OTHER_GUILD = "111", "999"
OWNER, ADMIN, MEMBER, PEER = "900", "700", "500", "501"
SESSION = "agent:main:discord:group:222"
OPERATORS = access_groups.AccessGroup(name="operators", profile="default", users=frozenset({ADMIN}),
                                      restricted=False, admin=True)
MEMBERS = access_groups.AccessGroup(name="members", profile="members", roles=frozenset({GUILD}))
POLICY = access_groups.ServerPolicy(platform="discord", scope_id=GUILD, groups=(OPERATORS, MEMBERS))
OWNERS = frozenset({OWNER})  # the bot's owners the table reads from ``discord.allow_admin_from``


def _owners(runner, platform):
    return OWNERS if str(getattr(platform, "value", platform)) == "discord" else frozenset()
SKILL_REFUSED = "⛔ Skill and bundle commands such as /demo are not available to your access group in this server."


def _resolution(source):
    if getattr(source, "scope_id", None) != GUILD:
        return access_groups.NOT_GOVERNED
    group = OPERATORS if source.user_id in OPERATORS.users else MEMBERS
    return access_groups.Resolution(governed=True, group=group, profile=None if group is OPERATORS else "members",
                                    via_role=group is MEMBERS)


def _current_access():
    from gateway.session_context import session_access_source

    source = session_access_source()
    access = _resolution(source) if source is not None else access_groups.NOT_GOVERNED
    if not access.admitted:
        return None
    return access_groups.AccessContext(platform="discord", scope_id=GUILD, group=access.group.name,
                                       profile=access.profile, restricted=access.group.restricted,
                                       admin=access.group.admin)


@pytest.fixture
def governed(monkeypatch):
    """The group core's answers for the table above."""
    monkeypatch.setattr(access_groups, "source_resolution", lambda runner, source: _resolution(source))
    monkeypatch.setattr(access_groups, "server_policy",
                        lambda runner, platform, scope_id, **_: POLICY if (platform, scope_id) == ("discord", GUILD) else None)
    monkeypatch.setattr(access_groups, "current_access", _current_access)
    monkeypatch.setattr(access_groups, "bot_owner_ids", _owners)


def _source(user_id, scope_id=GUILD):
    return SessionSource(platform=Platform.DISCORD, chat_id="222", chat_type="group", scope_id=scope_id,
                         user_id=user_id, user_name=f"name-{user_id}")


def _event(text, source):
    return MessageEvent(text=text, source=source, message_id="m1")


def _bot(extra):
    return _make_runner(platform_extra=extra)


# --- slash gating ----------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [{}, {"user_allowed_commands": ["model"], "group_user_allowed_commands": ["model"]}],
                         ids=["no-lists", "scope-command-lists"])
async def test_member_cannot_run_model_with_an_empty_admin_list(governed, extra):
    """Base: allowed (no ``allow_admin_from`` turns gating off); the scope command lists grant
    nothing in a governed server."""
    runner = _bot(extra)
    runner._handle_model_command = AsyncMock(return_value="model-ran")
    assert "⛔" in await runner._handle_message(_event("/model gpt-5", _source(MEMBER)))
    assert "Tier: user" in await runner._handle_message(_event("/whoami", _source(MEMBER)))
    runner._handle_model_command.assert_not_awaited()


@pytest.mark.asyncio
async def test_member_cannot_run_a_command_mid_run(governed):
    """The busy path gates through the same policy. Base: allowed."""
    runner = _bot({})
    runner._handle_restart_command = AsyncMock(return_value="restart-ran")
    source = _source(MEMBER)
    key = build_session_key(source)
    runner._running_agents[key] = MagicMock()
    runner._session_state(key).turn.started_ts = 0
    assert "⛔" in await runner._handle_message(_event("/restart", source))
    runner._handle_restart_command.assert_not_awaited()


OWNER_EXTRA = {"allow_admin_from": [OWNER], "group_allow_admin_from": [MEMBER]}
HOST_COMMANDS = [("/restart", "_handle_restart_command"), ("/update", "_handle_update_command"),
                 ("/approvals manual", "_handle_approvals_command"), ("/model gpt-5 --global", "_handle_model_command"),
                 ("/sethome", "_handle_set_home_command"), ("/agents", "_handle_agents_command"),
                 ("/save", "_handle_save_command"), ("/loop 5m ping --forever", "_handle_loop_command")]


@pytest.mark.asyncio
@pytest.mark.parametrize(("typed", "handler"), HOST_COMMANDS, ids=[c for c, _ in HOST_COMMANDS])
async def test_bot_owners_run_host_commands(governed, typed, handler):
    """``allow_admin_from`` of the bot's profile; a member listed in ``group_allow_admin_from`` only
    is no admin there. Base: the owner is refused (the group admin list names only the member)."""
    runner = _bot(OWNER_EXTRA)
    setattr(runner, handler, AsyncMock(return_value="ran"))
    assert await runner._handle_message(_event(typed, _source(OWNER))) == "ran"
    assert "⛔" in await runner._handle_message(_event(typed, _source(MEMBER)))


@pytest.mark.asyncio
@pytest.mark.parametrize(("typed", "handler"), HOST_COMMANDS, ids=[c for c, _ in HOST_COMMANDS])
async def test_server_admin_runs_no_host_command(governed, typed, handler):
    """A server admin who is no bot owner is not trusted with the host the bot shares with other
    servers."""
    runner = _bot(OWNER_EXTRA)
    setattr(runner, handler, AsyncMock(return_value="ran"))
    assert "⛔" in await runner._handle_message(_event(typed, _source(ADMIN)))
    getattr(runner, handler).assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("typed", "handler"), [("/title release", "_handle_title_command"),
                                                ("/stop", "_handle_stop_command"), ("/bg check", "_handle_background_command")])
async def test_server_admin_runs_its_own_sessions_commands(governed, typed, handler):
    """Base: refused (the bot's group admin list names only the member)."""
    runner = _bot(OWNER_EXTRA)
    setattr(runner, handler, AsyncMock(return_value="ran"))
    assert await runner._handle_message(_event(typed, _source(ADMIN))) == "ran"
    assert "⛔" in await runner._handle_message(_event(typed, _source(PEER)))  # an unlisted member


@pytest.mark.asyncio
@pytest.mark.parametrize(("user", "scope_id", "process_state_cleared"), [
    (ADMIN, GUILD, False), (OWNER, GUILD, True), (MEMBER, OTHER_GUILD, True),
], ids=["server-admin", "bot-owner", "ungoverned-server"])
async def test_a_server_admins_new_starts_only_its_own_session(governed, tmp_path, monkeypatch, user, scope_id,
                                                              process_state_cleared):
    """``/new`` also forgets the environment passthrough and credential files skills registered, which
    every session of the process shares: a server admin's ``/new`` leaves them to the other sessions and
    still starts its own. Base: a server admin's ``/new`` clears them for every server."""
    from terminal_backends import credential_files, env_passthrough

    home = tmp_path / ".hermes"
    (home / "creds").mkdir(parents=True)
    (home / "creds" / "service.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    runner = _bot(OWNER_EXTRA)  # MEMBER is the group admin of an ungoverned chat
    runner._read_user_config = lambda: {"approvals": {"destructive_slash_confirm": False}}
    runner.session_store._entries = {}
    runner.session_store.reset_session.return_value = runner.session_store.get_or_create_session.return_value
    env_passthrough.clear_env_passthrough()
    credential_files.clear_credential_files()
    try:
        env_passthrough.register_env_passthrough(["TENOR_API_KEY"])  # another server's turn loaded its skill
        assert credential_files.register_credential_file("creds/service.json")

        await runner._handle_message(_event("/new", _source(user, scope_id)))

        runner.session_store.reset_session.assert_called_once()
        assert env_passthrough.is_env_passthrough("TENOR_API_KEY") is not process_state_cleared
        assert bool(credential_files.get_credential_file_mounts()) is not process_state_cleared
    finally:
        env_passthrough.clear_env_passthrough()
        credential_files.clear_credential_files()


def test_only_bot_owners_set_a_goal_gate(governed):
    """``/goal gate add`` runs a shell command on the host: ``authorize_gate`` asks this."""
    runner = _bot(OWNER_EXTRA)
    assert runner._resume_caller_is_admin(_source(OWNER)) is True
    assert runner._resume_caller_is_admin(_source(ADMIN)) is False


def test_server_admin_answers_its_servers_approvals_by_text(governed):
    runner = _bot(OWNER_EXTRA)
    assert runner._check_slash_access(_source(ADMIN), "approve") is None
    assert runner._check_slash_access(_source(ADMIN), "deny") is None
    assert runner._check_slash_access(_source(PEER), "approve") is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["limits", "goal-add"])
async def test_server_admin_runs_no_exec_quick_command(governed, name):
    """Not even one named like a command it may run; the bot's owner runs it."""
    runner = _bot(OWNER_EXTRA)
    runner.config.quick_commands = {name: {"type": "exec", "command": "printf quick-command-ran"}}
    assert "⛔" in await runner._handle_message(_event(f"/{name}", _source(ADMIN)))
    assert await runner._handle_message(_event(f"/{name}", _source(OWNER))) == "quick-command-ran"


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["my_tool"])
async def test_server_admin_runs_no_plugin_command(governed, monkeypatch, name):
    """A plugin command is the bot's owners'."""
    from hermes_cli import plugins as plugins_mod

    ran = []
    monkeypatch.setattr(plugins_mod, "get_plugin_commands", lambda: {name: {"description": "probe"}})
    monkeypatch.setattr(plugins_mod, "get_plugin_command_handler",
                        lambda n: (lambda raw: ran.append(raw) or "ran") if n == name else None)
    runner = _bot(OWNER_EXTRA)
    assert "⛔" in (await runner._handle_message(_event(f"/{name}", _source(ADMIN))) or "")
    assert ran == []


@pytest.mark.asyncio
async def test_a_server_without_any_admin_is_still_gated(governed, monkeypatch):
    """No admin group and no ``allow_admin_from``: an empty admin list does not turn gating off there."""
    members_only = access_groups.ServerPolicy(platform="discord", scope_id=GUILD, groups=(MEMBERS,))
    monkeypatch.setattr(access_groups, "server_policy", lambda runner, platform, scope_id, **_: members_only)
    monkeypatch.setattr(access_groups, "bot_owner_ids", lambda runner, platform: frozenset())
    runner = _bot({})
    runner._handle_model_command = AsyncMock(return_value="model-ran")
    assert "⛔" in await runner._handle_message(_event("/model gpt-5", _source(MEMBER)))


@pytest.mark.asyncio
async def test_ungoverned_server_keeps_the_scope_lists(governed):
    runner = _bot({})
    runner._handle_model_command = AsyncMock(return_value="model-ran")
    assert await runner._handle_message(_event("/model gpt-5", _source(MEMBER, OTHER_GUILD))) == "model-ran"


def test_without_runner_or_source_the_scope_lists_decide(governed):
    from gateway.slash_access import governed_slash_policy

    assert governed_slash_policy(None, _source(MEMBER)) is None
    assert governed_slash_policy(_bot({}), None) is None


def _raise(runner, source):
    raise RuntimeError("table broke")


def test_a_resolution_error_leaves_only_the_floor(monkeypatch):
    from gateway.slash_access import policy_for_runner_source

    monkeypatch.setattr(access_groups, "source_resolution", _raise)
    policy = policy_for_runner_source(_bot({"allow_admin_from": [OWNER]}), _source(OWNER))
    assert policy.enabled and not policy.can_run(OWNER, "model") and policy.can_run(OWNER, "help")


# --- skill and bundle commands ---------------------------------------------------------------------


def _skill_runner(monkeypatch):
    _skill(monkeypatch)
    runner = _bot({})
    runner._admit_command_turn = AsyncMock(return_value=(True, "turn-ran"))
    return runner


@pytest.mark.asyncio
async def test_restricted_member_skill_command_is_refused(governed, monkeypatch):
    """Base: the skill is loaded into a turn."""
    runner = _skill_runner(monkeypatch)
    assert await runner._handle_message(_event("/demo do it", _source(MEMBER))) == SKILL_REFUSED
    runner._admit_command_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_restricted_member_bundle_command_is_refused(governed, monkeypatch):
    import agent.skill_bundles as bundles

    runner = _skill_runner(monkeypatch)
    monkeypatch.setattr(bundles, "resolve_bundle_command_key", lambda command: "/pack" if command == "pack" else None)
    monkeypatch.setattr(bundles, "build_bundle_invocation_message", lambda *a, **k: ("[pack]", ["demo"], []))
    reply = await runner._handle_message(_event("/pack do it", _source(MEMBER)))
    assert reply == SKILL_REFUSED.replace("/demo", "/pack")
    runner._admit_command_turn.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [_source(ADMIN), _source(MEMBER, OTHER_GUILD)], ids=["operator", "ungoverned"])
async def test_unrestricted_group_and_ungoverned_server_run_skills(governed, monkeypatch, source):
    runner = _skill_runner(monkeypatch)
    assert await runner._handle_message(_event("/demo do it", source)) == "turn-ran"


@pytest.mark.asyncio
async def test_a_resolution_error_refuses_a_skill_command(monkeypatch):
    runner = _skill_runner(monkeypatch)
    monkeypatch.setattr(access_groups, "source_resolution", _raise)
    assert await runner._handle_message(_event("/demo do it", _source(ADMIN))) == SKILL_REFUSED
    runner._admit_command_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_restricted_member_unknown_command_gets_the_unknown_reply(governed, monkeypatch):
    runner = _skill_runner(monkeypatch)
    reply = await runner._handle_message(_event("/nosuchthing", _source(MEMBER)))
    assert reply != SKILL_REFUSED and "nosuchthing" in reply


@pytest.mark.asyncio
@pytest.mark.usefixtures("authority_cwd_in_tmp")
async def test_restricted_member_skill_command_is_refused_mid_run(monkeypatch):
    """Mid-run, a skill command under the session authority is rewritten off the busy path; it is
    refused there too and never queued. Base: it runs after the turn."""
    from tests.gateway.test_messaging_slash_command_fifo import _start_a

    _skill(monkeypatch)
    member = access_groups.Resolution(governed=True, group=MEMBERS, profile="members", via_role=True)
    monkeypatch.setattr(access_groups, "source_resolution", lambda runner, source: member)
    rig = await _start_a(monkeypatch, "queue")
    await rig.adapter.handle_message(MessageEvent(text="/demo C", message_type=MessageType.COMMAND,
                                                  source=rig.source, message_id="C"))
    await async_wait_until(lambda: SKILL_REFUSED in rig.sent, what="the refusal")
    rig.finish.set()
    await rig.adapter.handle_message(MessageEvent(text="D", source=rig.source, message_id="D"))
    await async_wait_until(lambda: ("D", True) in rig.order, timeout=15, what="D to run")
    assert "C" not in [m for m, _ in rig.order], rig.order


# --- approval prompts ------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_prompts():
    from approval import gate as approval_mod, slash_confirm

    approval_mod._gateway_queues.clear()
    yield
    approval_mod._gateway_queues.clear()
    slash_confirm.clear(SESSION)


def _bot_ref(monkeypatch, extra):
    import gateway.run as gateway_run

    runner = SimpleNamespace(config=GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(enabled=True, extra=extra)}))
    monkeypatch.setattr(gateway_run, "_gateway_runner_ref", lambda: runner)


def _pending(requester):
    """Raise an approval inside *requester*'s turn, as the agent thread does (card shown whole)."""
    from approval import gate as approval_mod
    from approval.gateway_wait import _ApprovalEntry
    from gateway.session_context import clear_session_vars, set_session_vars

    source = _source(requester)
    tokens = set_session_vars(platform="discord", user_id=requester, user_name=source.user_name, chat_type="group",
                              session_key=SESSION, access_source=source)
    try:
        entry = _ApprovalEntry({"command": "rm -rf build"})
    finally:
        clear_session_vars(tokens)
    approval_mod._gateway_queues.setdefault(SESSION, []).append(entry)
    approval_mod.restrict_gateway_approval_card_to_deny(SESSION, entry.data["request_id"], restricted=False)
    return entry


async def _click(monkeypatch, extra, entry, clicker, choice="once"):
    """A click on the Discord card's button; the adapter answers with its own ``extra``."""
    from plugins.platforms.discord.adapter import DiscordAdapter
    from tests.gateway.test_discord_exec_approval_content import _capture_channel

    monkeypatch.setenv("DISCORD_ALLOW_ALL_USERS", "true")
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***", extra=extra))
    sent = _capture_channel(adapter)
    await adapter.send_exec_approval(chat_id="222", command="rm -rf build", session_key=SESSION,
                                     request_id=entry.data["request_id"])
    view = sent["view"]
    view._finalize_embed = AsyncMock()
    interaction = SimpleNamespace(
        user=SimpleNamespace(id=int(clicker), display_name=f"name-{clicker}", roles=[]),
        response=SimpleNamespace(send_message=AsyncMock(), edit_message=AsyncMock(), defer=AsyncMock()),
        message=SimpleNamespace(embeds=[]), channel_id=222)
    label = "platform.discord.approval.denied" if choice == "deny" else "platform.discord.approval.resolved_once"
    await view._resolve(interaction, choice, None, label)
    return entry.event.is_set()


@pytest.mark.asyncio
async def test_member_cannot_answer_an_operator_card(governed, monkeypatch):
    """Base: allowed (``approvers: ["*"]`` and no admin list let anyone admitted answer)."""
    write_approvers(DEFAULT)
    _bot_ref(monkeypatch, {})
    entry = _pending(ADMIN)
    assert entry.authority["approvers"] == [] and ADMIN in entry.authority["admins"]
    assert "approvers_only" not in entry.authority  # an unrestricted group's requester answers its own card
    assert await _click(monkeypatch, {}, entry, MEMBER) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("clicker", [ADMIN, OWNER])
async def test_server_admin_and_bot_owner_answer_a_member_card(governed, monkeypatch, clicker):
    """A server admin who is no admin of the bot answers (base: refused, the bot's group admin list
    names only the owner); so does the bot's owner."""
    extra = {"allow_admin_from": [OWNER], "group_allow_admin_from": [OWNER]}
    write_approvers(DEFAULT)
    _bot_ref(monkeypatch, extra)
    assert await _click(monkeypatch, extra, _pending(MEMBER), clicker) is True


@pytest.mark.asyncio
async def test_the_bots_group_admins_answer_no_governed_card(governed, monkeypatch):
    """The admins recorded with the card replace the bot's ``group_allow_admin_from``. Base: allowed."""
    extra = {"allow_admin_from": [OWNER], "group_allow_admin_from": [PEER]}
    write_approvers(DEFAULT)
    _bot_ref(monkeypatch, extra)
    assert await _click(monkeypatch, extra, _pending(MEMBER), PEER) is False


def test_a_wildcard_approver_is_dropped_and_listed_approvers_stay(governed, monkeypatch):
    write_approvers(["*", PEER])
    _bot_ref(monkeypatch, {})
    assert _pending(ADMIN).authority["approvers"] == [PEER]


def test_an_admins_picker_answers_to_the_servers_admins(governed, monkeypatch):
    """A ``/model`` picker an admin opened: the bot's group admin who is no admin of the server may
    not apply it (base: may); the bot's owner may."""
    from gateway.approval_actor import opener_authority, picker_refusal

    extra = {"allow_admin_from": [OWNER], "group_allow_admin_from": [PEER]}
    _bot_ref(monkeypatch, extra)
    on_selected = SimpleNamespace(prompt_authority=opener_authority(_event("/model", _source(ADMIN))))
    assert picker_refusal(on_selected, PEER, extra=extra) is not None
    assert picker_refusal(on_selected, OWNER, extra=extra) is None
    assert picker_refusal(on_selected, ADMIN, extra=extra) is None


@pytest.mark.asyncio
async def test_only_bot_owners_approve_permanently(governed, monkeypatch):
    """``always`` adds the command to the host's allowlist: a server admin approves once, not always
    (base: always too); the bot's owner approves always."""
    from approval.gate import resolve_gateway_approval_card
    from gateway.approval_actor import approval_refusal

    extra = {"allow_admin_from": [OWNER]}
    write_approvers(DEFAULT)
    _bot_ref(monkeypatch, extra)
    entry = _pending(MEMBER)
    rid = entry.data["request_id"]
    assert approval_refusal(SESSION, ADMIN, extra=extra, request_id=rid, choice="always") is not None
    assert resolve_gateway_approval_card(SESSION, "always", rid, actor_id=ADMIN, extra=extra) == 0
    assert not entry.event.is_set()
    assert approval_refusal(SESSION, ADMIN, extra=extra, request_id=rid, choice="once") is None
    assert approval_refusal(SESSION, OWNER, extra=extra, request_id=rid, choice="always") is None


@pytest.mark.asyncio
async def test_restricted_member_cannot_approve_its_own_card(governed, monkeypatch):
    """``approvers_only``: the requester of a restricted group approves nothing. Base: allowed."""
    write_approvers(DEFAULT)
    _bot_ref(monkeypatch, {})
    entry = _pending(MEMBER)
    assert entry.authority.get("approvers_only") is True
    assert await _click(monkeypatch, {}, entry, MEMBER) is False


@pytest.mark.asyncio
async def test_restricted_member_may_still_deny_its_own_card(governed, monkeypatch):
    write_approvers(DEFAULT)
    _bot_ref(monkeypatch, {})
    assert await _click(monkeypatch, {}, _pending(MEMBER), MEMBER, "deny") is True


@pytest.mark.asyncio
async def test_member_cannot_confirm_an_admins_slash_command(governed, monkeypatch):
    """A slash confirmation (``/new``) is raised outside any turn; the command's chat decides. Base:
    any admitted member's button answers it."""
    from approval import slash_confirm
    from gateway.approval_actor import slash_confirm_refusal
    from tests.gateway.test_destructive_slash_confirm import _make_runner as _confirm_runner

    write_approvers(DEFAULT)
    _bot_ref(monkeypatch, {})
    runner = _confirm_runner()
    runner._read_user_config = lambda: {"approvals": {"destructive_slash_confirm": True}}
    runner._session_key_for_source = lambda src: SESSION
    runner.adapters = {Platform.DISCORD: runner.adapters[Platform.TELEGRAM]}
    await runner._maybe_confirm_destructive_slash(event=_event("/new", _source(ADMIN)), command="new", title="/new",
                                                  detail="Discards history.", execute=AsyncMock(return_value="reset"))
    confirm_id = slash_confirm.get_pending(SESSION)["confirm_id"]
    assert slash_confirm_refusal(SESSION, confirm_id, MEMBER, extra={}) is not None
    assert slash_confirm_refusal(SESSION, confirm_id, ADMIN, extra={}) is None


async def _always(monkeypatch, runner, surface, answerer, scope_id, confirm_id):
    """Answer the pending slash confirm with "Always" as *surface* delivers it."""
    if surface == "button":
        from plugins.platforms.discord.adapter import DiscordAdapter
        from tests.gateway.test_discord_exec_approval_content import _capture_channel

        monkeypatch.setenv("DISCORD_ALLOW_ALL_USERS", "true")
        adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***"))
        sent = _capture_channel(adapter)
        await adapter.send_slash_confirm(chat_id="222", title="/new", message="Discards history.",
                                         session_key=SESSION, confirm_id=confirm_id)
        view = sent["view"]
        view._finalize_embed = AsyncMock()
        interaction = SimpleNamespace(
            user=SimpleNamespace(id=int(answerer), display_name=f"name-{answerer}", roles=[]),
            response=SimpleNamespace(send_message=AsyncMock(), edit_message=AsyncMock(), defer=AsyncMock()),
            followup=SimpleNamespace(send=AsyncMock()), message=SimpleNamespace(embeds=[]), channel_id=222)
        await view._resolve(interaction, "always", None, "platform.discord.slash_confirm.resolved_always")
    elif surface == "text":
        await runner._hm_slash_confirm_reply(_event("/always", _source(answerer, scope_id)), SESSION)
    else:
        from gateway.relay.prompt_resolvers import resolve_slash_confirm

        actor = {"actor_id": answerer, "admin_ids": (), "admitted": True}  # the relay's prompt_actor
        await resolve_slash_confirm(MagicMock(), {"session_key": SESSION, "confirm_id": confirm_id, "actor": actor},
                                    "always", "222", {})


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["button", "text", "relay"])
@pytest.mark.parametrize(("requester", "answerer", "scope_id", "turned_off"), [
    (ADMIN, ADMIN, GUILD, False), (OWNER, ADMIN, GUILD, False), (ADMIN, OWNER, GUILD, True),
    (ADMIN, ADMIN, OTHER_GUILD, True),
], ids=["server-admins-own", "server-admin-on-an-owners", "bot-owner", "ungoverned-server"])
async def test_only_bot_owners_turn_a_slash_confirmation_off(governed, monkeypatch, surface, requester, answerer,
                                                             scope_id, turned_off):
    """"Always" on a command's confirmation (``/new``) also writes ``approvals.destructive_slash_confirm:
    false`` to the host's config.yaml: in a governed server a server admin's "Always" runs the command once
    and turns nothing off (base: turned off for every server); a bot owner's turns it off, as anyone's
    does outside governed servers."""
    import hermes_yaml as yaml
    from approval import slash_confirm
    from hermes_constants import get_hermes_home
    from tests.gateway.test_destructive_slash_confirm import _make_runner as _confirm_runner

    write_approvers(DEFAULT)
    _bot_ref(monkeypatch, {})
    runner = _confirm_runner()
    runner._read_user_config = lambda: {"approvals": {"destructive_slash_confirm": True}}
    runner._session_key_for_source = lambda src: SESSION
    runner.adapters = {Platform.DISCORD: runner.adapters[Platform.TELEGRAM]}
    execute = AsyncMock(return_value="reset")
    await runner._maybe_confirm_destructive_slash(event=_event("/new", _source(requester, scope_id)), command="new",
                                                  title="/new", detail="Discards history.", execute=execute)

    await _always(monkeypatch, runner, surface, answerer, scope_id, slash_confirm.get_pending(SESSION)["confirm_id"])

    execute.assert_awaited_once()
    approvals = yaml.safe_load((get_hermes_home() / "config.yaml").read_text(encoding="utf-8"))["approvals"]
    assert (approvals.get("destructive_slash_confirm") is False) is turned_off


@pytest.mark.asyncio
async def test_ungoverned_card_keeps_todays_authority(governed, monkeypatch):
    write_approvers(DEFAULT)
    _bot_ref(monkeypatch, {})
    from approval import gate as approval_mod
    from approval.gateway_wait import _ApprovalEntry
    from gateway.session_context import clear_session_vars, set_session_vars

    source = _source(ADMIN, OTHER_GUILD)
    tokens = set_session_vars(platform="discord", user_id=ADMIN, chat_type="group", session_key=SESSION,
                              access_source=source)
    try:
        entry = _ApprovalEntry({"command": "rm -rf build"})
    finally:
        clear_session_vars(tokens)
    assert "admins" not in entry.authority and entry.authority["approvers"] == ["*"]
    approval_mod._gateway_queues.setdefault(SESSION, []).append(entry)
    approval_mod.restrict_gateway_approval_card_to_deny(SESSION, entry.data["request_id"], restricted=False)
    assert await _click(monkeypatch, {}, entry, MEMBER) is True


def test_a_resolution_error_leaves_a_prompt_to_listed_approvers(monkeypatch):
    from approval.context import prompt_authority
    from gateway.session_context import access_source_scope

    def boom():
        raise RuntimeError("table broke")
    monkeypatch.setattr(access_groups, "current_access", boom)
    with access_source_scope(_source(ADMIN)):
        authority = prompt_authority(ADMIN, "name", "group")
    assert authority["approvers_only"] is True and authority["admins"] == [] and "*" not in authority["approvers"]


def test_through_the_real_table_gating_reads_admins_and_tiers_from_config(tmp_path, monkeypatch):
    """No patched core: the table comes from config.yaml in a temporary ``HERMES_HOME``. The bot's
    owner runs everything, the admin group's user only the server-admin commands, a role member the
    floor; a server without an entry is left to the scope lists."""
    from unittest.mock import patch

    import hermes_yaml as yaml
    from gateway import access_check, slash_access
    from gateway.access_check import CheckResult
    from gateway.config import load_gateway_config
    from hermes_cli.plugins import discover_plugins
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    discover_plugins()  # Discord's registry entry declares the access-group seam
    monkeypatch.setattr(access_check, "check_restricted_profile",  # its own tests judge the baseline check
                        lambda home, *, platform, groups, **_kw: CheckResult(ok=True))
    monkeypatch.setattr(access_groups, "SIGNATURE_INTERVAL_S", 0.0, raising=False)
    groups = [{"name": "operators", "users": [ADMIN], "profile": "default", "restricted": False, "admin": True},
              {"name": "members", "roles": [GUILD], "profile": "members"}]
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"discord": {"allow_admin_from": [OWNER]}, "gateway": {
        "multiplex_profiles": True, "access_groups": {"discord": {GUILD: {"groups": groups}}}}}), encoding="utf-8")
    served = [("default", tmp_path), ("members", tmp_path / "profiles" / "members")]
    runner = _bot({"allow_admin_from": [OWNER]})
    runner.config = load_gateway_config()
    runner.config.platforms[Platform.DISCORD] = PlatformConfig(enabled=True, token="***",
                                                               extra={"allow_admin_from": [OWNER]})
    runner._primary_profile_name = "default"

    def policy(user_id, scope_id=GUILD):
        source = _source(user_id, scope_id)
        source.sender_role_ids = frozenset({scope_id})
        return slash_access.policy_for_runner_source(runner, source)

    with patch("hermes_cli.profiles.profiles_to_serve", return_value=served):
        owner, admin, member = policy(OWNER), policy(ADMIN), policy(MEMBER)
        ungoverned = slash_access.governed_slash_policy(runner, _source(MEMBER, OTHER_GUILD))

    assert owner.enabled and owner.is_admin(OWNER)
    assert admin.enabled and not admin.is_admin(ADMIN)
    assert admin.user_allowed_commands == slash_access._server_admin_commands() != frozenset()
    assert member.enabled and not member.is_admin(MEMBER) and member.user_allowed_commands == frozenset()
    assert ungoverned is None


@pytest.mark.parametrize("change", ["pause", "regroup"])
def test_a_prompt_whose_turn_no_group_runs_any_more_is_approved_by_admins_only(tmp_path, monkeypatch, change):
    """A member's restricted turn raises an approval prompt after the server was paused, or after its
    group was pointed at another profile: the prompt never falls back to the ungoverned authority (any
    admitted sender, the requester included, approving); the server's admins and the bot's owners
    approve, a listed approver no longer does, the requester may only deny. Real table from config.yaml in a temporary ``HERMES_HOME``."""
    from unittest.mock import patch

    import gateway.run as gateway_run
    import hermes_yaml as yaml
    from approval.context import prompt_authority
    from gateway import access_check
    from gateway.access_check import CheckResult
    from gateway.approval_actor import approval_commands, may_answer
    from gateway.session_context import access_source_scope
    from hermes_cli.plugins import discover_plugins
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    discover_plugins()  # Discord's registry entry declares the access-group seam
    monkeypatch.setattr(access_check, "check_restricted_profile",  # its own tests judge the baseline check
                        lambda home, *, platform, groups, **_kw: CheckResult(ok=True))
    monkeypatch.setattr(access_groups, "SIGNATURE_INTERVAL_S", 0.0, raising=False)
    extra = {"allow_admin_from": [OWNER]}

    def write(paused=False, profile="members"):
        groups = [{"name": "operators", "users": [ADMIN], "profile": "default", "restricted": False, "admin": True},
                  {"name": "members", "roles": [GUILD], "profile": profile}]
        (tmp_path / "config.yaml").write_text(yaml.safe_dump({"discord": extra, "approvals": {"approvers": [PEER]}, "gateway": {
            "multiplex_profiles": True, "access_groups": {"discord": {GUILD: {"paused": paused, "groups": groups}}}}}),
            encoding="utf-8")

    runner = _bot(extra)
    runner.config.multiplex_profiles = True
    runner._primary_profile_name = "default"
    monkeypatch.setattr(gateway_run, "_gateway_runner_ref", lambda: runner)
    served = [(name, tmp_path if name == "default" else tmp_path / "profiles" / name)
              for name in ("default", "members", "members2")]
    turn = _source(MEMBER)
    turn.profile, turn.sender_role_ids = "members", frozenset({GUILD})
    with patch("hermes_cli.profiles.profiles_to_serve", return_value=served):
        write()
        with access_source_scope(turn):
            assert access_groups.current_access() is not None
        write(paused=True) if change == "pause" else write(profile="members2")
        with access_source_scope(turn):
            assert access_groups.current_access() is None
            authority = prompt_authority(MEMBER, "m", "group")

    def approves(actor):
        return may_answer(authority, actor, extra=dict(extra), commands=approval_commands("once"))

    assert authority["approvers"] == [] and authority["approvers_only"] is True
    assert approves(ADMIN) and approves(OWNER)
    assert not approves(MEMBER) and not approves(PEER)
    assert may_answer(authority, MEMBER, extra=dict(extra), commands=approval_commands("deny"))
