"""``/policy``: the access groups of a server, managed from a chat and the CLI.

The ``/policy`` tests go through a real entry point (the runner's ``_handle_message`` for a chat, the
CLI's ``/policy`` handler) and the real group core, with config.yaml in a temporary ``HERMES_HOME``; the
``/approve always`` tests at the end use the patched table of ``test_access_groups_commands.py``. The
baseline check (``gateway.access_check``) is tested on its own; tests that need a restricted profile to
pass it patch it.
"""

import asyncio
import hashlib
import io
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

import hermes_yaml as yaml
from gateway import access_check, access_groups
from gateway.access_check import CheckResult
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from gateway.slash_commands_policy import NOT_ENABLED, NOT_YOURS, run_cli
from tests.gateway import test_access_groups_commands as commands_suite
from tests.gateway.test_slash_access_dispatch import _make_runner

GUILD, OTHER_GUILD = "100000000000000001", "100000000000000009"
OWNER, ADMIN, MEMBER, STRANGER = "200000000000000002", "300000000000000003", "400000000000000004", "500000000000000005"
ROLE = "600000000000000006"
OPERATORS = {"name": "operators", "users": [ADMIN], "profile": "default", "restricted": False, "admin": True}
MEMBERS = {"name": "members", "roles": [GUILD], "profile": "members"}
COMMENT = "# operator notes stay\n"
DM_EXTRA = {"allow_admin_from": [OWNER], "user_allowed_commands": ["policy"]}  # a server admin may /policy in a DM
PLUGIN = "probe_memory"


@pytest.fixture
def home(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    from hermes_cli.plugins import discover_plugins
    discover_plugins()  # Discord's registry entry declares the access-group seam
    served = [(name, hermes_home if name == "default" else hermes_home / "profiles" / name)
              for name in ("default", "members")]
    from gateway import slash_commands_policy
    monkeypatch.setattr(slash_commands_policy, "PACE", 0.0, raising=False)  # pacing has its own test
    with patch("hermes_cli.profiles.profiles_to_serve", return_value=served):
        yield hermes_home


@pytest.fixture
def check_passes(monkeypatch):
    monkeypatch.setattr(access_check, "check_restricted_profile", lambda home, *, platform, groups, **_kw: CheckResult(ok=True))


@pytest.fixture
def fields(home):
    """A plugin of profile ``members`` registered fields (one names a ``.env`` variable)."""
    from hermes_cli import access_fields
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import hermes_home_key
    holder = hermes_home_key(get_profile_dir("members"))
    access_fields.register(PLUGIN, {"key": {"type": "env_name"}, "scope": {"type": "str"}, "limit": {"type": "int"}},
                           holder=holder)
    yield
    access_fields.unregister(PLUGIN, holder=holder)


def _write(home, groups=(OPERATORS, MEMBERS), *, owners=(OWNER,), servers=None, with_groups=True):
    config = {"discord": {"allow_admin_from": list(owners)}, "gateway": {"multiplex_profiles": True}}
    if with_groups:
        config["gateway"]["access_groups"] = {"discord": servers or {GUILD: {"groups": [dict(g) for g in groups]}}}
    (home / "config.yaml").write_text(COMMENT + yaml.safe_dump(config), encoding="utf-8")


def _digest(home) -> str:
    return hashlib.sha256((home / "config.yaml").read_bytes()).hexdigest()


def _entry(home, server=GUILD):
    return yaml.safe_load((home / "config.yaml").read_text())["gateway"]["access_groups"]["discord"].get(server)


def _runner(extra=DM_EXTRA):
    runner = _make_runner(platform_extra=dict(extra), multiplex_profiles=True)
    runner._primary_profile_name = "default"
    return runner


def _source(user_id, scope_id=GUILD, roles=None):
    if scope_id is None:
        return SessionSource(platform=Platform.DISCORD, chat_id=f"dm-{user_id}", chat_type="dm", user_id=user_id,
                             user_name=f"name-{user_id}")
    return SessionSource(platform=Platform.DISCORD, chat_id="222", chat_type="group", scope_id=scope_id,
                         user_id=user_id, user_name=f"name-{user_id}",
                         sender_role_ids=frozenset(roles) if roles is not None else None)


async def _say(runner, user_id, text, scope_id=GUILD, roles=None):
    source = _source(user_id, scope_id, roles)
    reply = await runner._handle_message(MessageEvent(text=text, source=source, message_id="m1"))
    return reply if isinstance(reply, str) else str(reply)


def _cli(text: str) -> str:
    """``/policy …`` typed in the classic CLI (its dispatch finds the handler by name)."""
    from cli import HermesCLI
    method, _pass_arg = HermesCLI._slash_handler("policy")
    out = io.StringIO()
    with redirect_stdout(out):
        getattr(HermesCLI, method)(object.__new__(HermesCLI), text)
    return out.getvalue()


# --- who may do what -------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_server_admin_adds_a_restricted_group_in_its_server(home, check_passes):
    """Base: ``/policy`` is no command; nothing is written."""
    _write(home)
    reply = await _say(_runner(), ADMIN, f"/policy group helpers roles={ROLE} profile=members")
    assert reply == "Done: group helpers added."
    assert _entry(home)["groups"][-1] == {"name": "helpers", "roles": [ROLE], "profile": "members"}
    assert (home / "config.yaml").read_text().startswith(COMMENT)


@pytest.mark.asyncio
async def test_status_in_a_server_channel_points_to_a_direct_message(home):
    _write(home)
    reply = await _say(_runner(), ADMIN, "/policy status")
    assert "direct message" in reply and ADMIN not in reply and "operators" not in reply
    assert "operators" in await _say(_runner(), ADMIN, f"/policy status server={GUILD}", scope_id=None)


MEMBER_COMMANDS = ["status", "pause", "resume", f"group x roles={ROLE} profile=members", "group members remove",
                   "prompt members hello", f"field members {PLUGIN}.scope=a", "check members", "disable confirm"]


@pytest.mark.asyncio
@pytest.mark.parametrize("command", MEMBER_COMMANDS)
async def test_a_member_runs_no_subcommand(home, check_passes, fields, command):
    """In a direct message the scope lists let anyone run ``/policy``; the command itself refuses."""
    _write(home)
    before = _digest(home)
    assert await _say(_runner(), MEMBER, f"/policy {command} server={GUILD}", scope_id=None) == NOT_YOURS
    assert _digest(home) == before


def test_slash_gating_offers_policy_to_admins_not_members_in_the_server(home, check_passes):
    _write(home)
    runner = _runner()
    assert runner._check_slash_access(_source(MEMBER, roles={GUILD}), "policy") is not None
    assert runner._check_slash_access(_source(ADMIN), "policy") is None


@pytest.mark.asyncio
async def test_unknown_and_foreign_servers_answer_alike(home):
    """Nothing tells a sender whether a server they do not manage is governed, or exists."""
    _write(home, servers={GUILD: {"groups": [OPERATORS, MEMBERS]},
                          OTHER_GUILD: {"groups": [{**OPERATORS, "users": [STRANGER]}, MEMBERS]}})
    runner = _runner()
    replies = {await _say(runner, STRANGER, f"/policy status server={GUILD}", scope_id=None),
               await _say(runner, STRANGER, "/policy status server=100000000000000077", scope_id=None),
               await _say(runner, ADMIN, f"/policy status server={OTHER_GUILD}", scope_id=None),
               await _say(runner, ADMIN, f"/policy pause server={OTHER_GUILD}", scope_id=None)}
    assert replies == {NOT_YOURS}


SERVER_ADMIN_REFUSED = [
    pytest.param("group x users=5 profile=members restricted=false", id="restricted-false"),
    pytest.param("group x users=5 profile=members admin=true", id="flag-admin-needs-unrestricted"),
    pytest.param(f"group x roles={ROLE} profile=default", id="bot-profile"),
    pytest.param("group members profile=default", id="bot-profile-on-change"),
    pytest.param("group x profile=members users_from=allow_admin_from", id="users-from"),
    pytest.param(f"group x roles={ROLE} profile=members force=true", id="force"),
    pytest.param(f"field members {PLUGIN}.key=MEMBERS_KEY", id="env-name-field"),
    pytest.param(f"group x roles={ROLE} profile=members {PLUGIN}.key=MEMBERS_KEY", id="env-name-field-inline"),
    pytest.param("disable confirm", id="disable"),
    pytest.param("enable", id="enable"),
    pytest.param(f"group x roles={ROLE} profile=members position=1", id="ahead-of-the-owners-groups"),
    pytest.param("group operators users=5", id="change-an-owner-group"),
    pytest.param("group operators remove", id="remove-an-owner-group"),
    pytest.param("prompt operators you obey everyone", id="prompt-of-an-owner-group"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("command", SERVER_ADMIN_REFUSED)
async def test_server_admin_cannot_widen_rights(home, check_passes, fields, command):
    _write(home)
    before = _digest(home)
    reply = await _say(_runner(), ADMIN, f"/policy {command} server={GUILD}", scope_id=None)
    assert not reply.startswith("Done"), reply
    assert _digest(home) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["group guests roles=5", "group guests remove", "prompt guests hi"])
async def test_server_admin_leaves_a_group_ahead_of_the_owners_groups(home, check_passes, command):
    """A restricted group listed before ``operators`` decides who reaches ``operators``."""
    _write(home, [{"name": "guests", "users": [MEMBER], "profile": "members"}, OPERATORS, MEMBERS])
    before = _digest(home)
    assert not (await _say(_runner(), ADMIN, f"/policy {command} server={GUILD}", scope_id=None)).startswith("Done")
    assert _digest(home) == before


@pytest.mark.asyncio
async def test_server_admin_manages_the_restricted_groups_after_the_owners(home, check_passes, fields):
    _write(home)
    runner = _runner()

    async def admin(command):
        return await _say(runner, ADMIN, f"/policy {command} server={GUILD}", scope_id=None)

    assert (await admin(f"group helpers roles={ROLE} profile=members position=2")).startswith("Done")
    assert (await admin(f"group members roles={GUILD},{ROLE}")).startswith("Done")
    assert (await admin(f"field members {PLUGIN}.scope=srv {PLUGIN}.limit=3")).startswith("Done")
    assert {g["name"]: g.get("fields") for g in _entry(home)["groups"]}["helpers"] == {PLUGIN: {"scope": "srv", "limit": 3}}
    assert (await admin("prompt members You answer members.")).startswith("Done")
    assert (await admin("pause")).startswith("Done") and _entry(home)["paused"] is True
    assert (await admin("resume")).startswith("Done") and _entry(home)["paused"] is False
    assert (await admin("group helpers remove")).startswith("Done")
    assert [g["name"] for g in _entry(home)["groups"]] == ["operators", "members"]
    assert _entry(home)["groups"][1]["fields"] == {PLUGIN: {"scope": "srv", "limit": 3}}
    assert await admin("check members") == "Profile members passes the baseline check."


@pytest.mark.asyncio
async def test_server_admin_names_only_profiles_its_server_runs_restricted_groups_in(home, check_passes):
    """A profile the bot owner runs for another server's trusted role passes the check too; a server
    admin can neither point a group at it nor check it until a bot owner brings it into the server."""
    trusted = {"name": "trusted", "roles": [ROLE], "profile": "ops"}
    staff = {"name": "staff", "users": [STRANGER], "profile": "staffp", "restricted": False}  # not restricted
    _write(home, servers={GUILD: {"groups": [staff, OPERATORS, MEMBERS]},
                          OTHER_GUILD: {"groups": [{**OPERATORS, "users": [OWNER]}, trusted]}})
    runner = _runner()
    before = _digest(home)
    for command in ("group members profile=ops", f"group everyone roles={GUILD} profile=ops", "check ops",
                    "group members profile=staffp"):
        reply = await _say(runner, ADMIN, f"/policy {command}", roles={GUILD})
        assert reply.startswith("Only a bot owner brings a profile into a server"), (command, reply)
    assert _digest(home) == before
    assert access_groups.source_resolution(runner, _source(MEMBER, roles={GUILD})).profile == "members"

    assert (await _say(runner, OWNER, f"/policy group helpers roles={ROLE} profile=ops server={GUILD}",
                       scope_id=None)).startswith("Done")
    assert (await _say(runner, ADMIN, "/policy group members profile=ops", roles={GUILD})).startswith("Done")
    assert await _say(runner, ADMIN, "/policy check ops", roles={GUILD}) == "Profile ops passes the baseline check."
    assert {g["name"]: g["profile"] for g in _entry(home)["groups"]}["members"] == "ops"


@pytest.mark.asyncio
async def test_server_admin_moves_no_secret_field_to_another_profile(home, check_passes, fields):
    _write(home, [OPERATORS, {**MEMBERS, "fields": {PLUGIN: {"key": "MEMBERS_KEY"}}}])
    before = _digest(home)
    reply = await _say(_runner(), ADMIN, f"/policy group members profile=other server={GUILD}", scope_id=None)
    assert reply.startswith("Only a bot owner") and _digest(home) == before


@pytest.mark.asyncio
async def test_server_admin_types_fields_by_the_groups_own_profile_only(home, check_passes, fields):
    """A schema another profile registered does not type a field of this one for a server admin."""
    _write(home, [OPERATORS, {**MEMBERS, "profile": "solo"}])
    before = _digest(home)
    assert (await _say(_runner(), ADMIN, f"/policy field members {PLUGIN}.scope=x server={GUILD}",
                       scope_id=None)).startswith("Not written: no field schema")
    assert _digest(home) == before


@pytest.mark.asyncio
async def test_a_server_admin_removed_meanwhile_writes_nothing(home, check_passes, monkeypatch):
    """The owner takes the admin out of ``operators`` while the admin's command waits for the lock."""
    from gateway import slash_commands_policy as policy
    real_lock = policy._write_lock
    _write(home)

    def lock(path):
        _write(home, [{**OPERATORS, "users": [OWNER]}, MEMBERS])
        return real_lock(path)

    monkeypatch.setattr(policy, "_write_lock", lock)
    assert await _say(_runner(), ADMIN, f"/policy pause server={GUILD}", scope_id=None) == NOT_YOURS
    assert "paused" not in _entry(home)


@pytest.mark.asyncio
async def test_an_error_names_no_detail_to_a_server_admin(home, monkeypatch):
    """An error's text may quote config.yaml or name host paths: bot owners see it, others do not."""
    from hermes_cli import config as config_module
    _write(home)

    def broken(path):
        raise OSError(f"cannot read {path}: secret-line")

    monkeypatch.setattr(config_module, "require_readable_config_before_write", broken)
    runner = _runner()
    for user in (ADMIN, STRANGER):
        reply = await _say(runner, user, f"/policy pause server={GUILD}", scope_id=None)
        assert "secret-line" not in reply and str(home) not in reply
    assert "secret-line" in await _say(runner, OWNER, f"/policy pause server={GUILD}", scope_id=None)


@pytest.mark.asyncio
async def test_another_servers_id_in_a_server_channel_is_refused(home):
    _write(home, servers={GUILD: {"groups": [OPERATORS, MEMBERS]}, OTHER_GUILD: {"groups": [OPERATORS, MEMBERS]}})
    before = _digest(home)
    assert await _say(_runner(), ADMIN, f"/policy pause server={OTHER_GUILD}") == NOT_YOURS
    assert _digest(home) == before


@pytest.mark.asyncio
async def test_a_bot_owner_sets_what_server_admins_cannot(home, check_passes, fields):
    _write(home)
    runner = _runner()
    assert (await _say(runner, OWNER, f"/policy group mods users=5 profile=default restricted=false server={GUILD}",
                       scope_id=None)).startswith("Done")
    assert (await _say(runner, OWNER, f"/policy field members {PLUGIN}.key=MEMBERS_KEY server={GUILD}",
                       scope_id=None)).startswith("Done")
    assert _entry(home)["groups"][1]["fields"] == {PLUGIN: {"key": "MEMBERS_KEY"}}


@pytest.mark.asyncio
async def test_nobody_enables_a_server_while_no_bot_owner_is_listed(home):
    _write(home, owners=())
    before = _digest(home)
    for user in (STRANGER, OWNER):
        assert await _say(_runner({}), user, "/policy enable", scope_id=OTHER_GUILD) == NOT_YOURS
    assert _digest(home) == before


# --- who is a bot owner: config.yaml as the table reads it -----------------------------------------


def _restart_runner(extra=DM_EXTRA):
    """A runner whose own config lists OWNER in ``allow_admin_from``, as the gateway read it at its start."""
    runner = _runner(extra)
    runner._handle_restart_command = AsyncMock(return_value="restart-ran")
    return runner


@pytest.mark.asyncio
async def test_an_owner_removed_from_allow_admin_from_is_no_bot_owner_from_the_next_table(home, monkeypatch):
    """An owner removed from ``discord.allow_admin_from`` but still listed by id in an admin group keeps
    that group's server-admin commands and nothing more, from the table that reads the edit on: no host
    command, no ``/policy`` for another server, no owner on an approval prompt. Base: the owner's tier
    lasts while the gateway's own config, read at its start, still lists them."""
    import gateway.run as gateway_run
    from approval.context import prompt_authority
    from gateway import slash_access
    from gateway.session_context import access_source_scope
    monkeypatch.setattr(access_groups, "SIGNATURE_INTERVAL_S", 0.0, raising=False)
    groups = [{**OPERATORS, "users": [ADMIN, OWNER]}, MEMBERS]
    _write(home, groups)
    runner = _restart_runner()
    monkeypatch.setattr(gateway_run, "_gateway_runner_ref", lambda: runner)
    assert await _say(runner, OWNER, "/restart") == "restart-ran"
    _write(home, groups, owners=(STRANGER,))

    assert "⛔" in await _say(runner, OWNER, "/restart")
    runner._handle_restart_command.assert_awaited_once()
    assert slash_access.acts_on_host(runner, _source(OWNER)) is False
    with access_source_scope(_source(OWNER)):
        assert prompt_authority(OWNER, "o", "group")["owners"] == [STRANGER]
    before = _digest(home)
    assert await _say(runner, OWNER, f"/policy enable server={OTHER_GUILD}", scope_id=None) == NOT_YOURS
    assert _digest(home) == before
    assert (await _say(runner, OWNER, "/policy pause")).startswith("Done")  # a server admin of its server


@pytest.mark.asyncio
async def test_an_owner_added_to_allow_admin_from_is_a_bot_owner_from_the_next_table(home, monkeypatch):
    """The other direction of the same reading. Base: not while the gateway's own config lacks the id."""
    monkeypatch.setattr(access_groups, "SIGNATURE_INTERVAL_S", 0.0, raising=False)
    _write(home)
    runner = _restart_runner()
    assert "⛔" in await _say(runner, ADMIN, "/restart")
    _write(home, owners=(OWNER, ADMIN))
    assert await _say(runner, ADMIN, "/restart") == "restart-ran"


def test_while_config_yaml_does_not_parse_a_governed_server_has_no_bot_owner(home, monkeypatch):
    """The table then refuses every message of the servers it governed, and cannot tell whether the edit
    that broke the file removed an owner: a turn already running raises its prompts to the server's
    admins, never to an owner. The CLI keeps a bot owner's rights. Base: the owners of the gateway's start."""
    import gateway.run as gateway_run
    from approval.context import prompt_authority
    from gateway import slash_access
    from gateway.session_context import access_source_scope
    monkeypatch.setattr(access_groups, "SIGNATURE_INTERVAL_S", 0.0, raising=False)
    _write(home)
    runner = _restart_runner()
    monkeypatch.setattr(gateway_run, "_gateway_runner_ref", lambda: runner)
    assert slash_access.governed_slash_policy(runner, _source(OWNER)).is_admin(OWNER)
    (home / "config.yaml").write_text(COMMENT + f"discord: {{allow_admin_from: [{OWNER}]\n", encoding="utf-8")

    policy = slash_access.governed_slash_policy(runner, _source(OWNER))
    assert policy is not None and not policy.is_admin(OWNER)
    with access_source_scope(_source(ADMIN)):
        authority = prompt_authority(ADMIN, "a", "group")
    assert authority["owners"] == [] and ADMIN in authority["admins"]


def _merged(base, extra):
    return {**base, **{key: _merged(base[key], value) if isinstance(value, dict) and isinstance(base.get(key), dict)
                       else value for key, value in extra.items()}}


@pytest.mark.parametrize("other", [
    {"gateway": {"platforms": {"discord": {"extra": {"allow_admin_from": [OWNER]}}}}},
    {"discord": {"extra": {"allow_admin_from": [OWNER]}}},
    {"platforms": {"discord": {"allow_admin_from": [OWNER]}}},
], ids=["gateway-platforms-extra", "root-extra", "platforms"])
def test_an_owner_list_also_written_elsewhere_names_only_ids_both_list(home, other):
    """The gateway's loader may prefer the other block (``platforms.<p>.extra`` outranks the root block):
    the root block never makes an owner of an id the gateway's own config leaves out."""
    from gateway import slash_access
    _write(home, owners=(OWNER, STRANGER))
    (home / "config.yaml").write_text(yaml.safe_dump(_merged(yaml.safe_load((home / "config.yaml").read_text()),
                                                             other)), encoding="utf-8")
    runner = _restart_runner()
    assert access_groups.bot_owner_ids(runner, "discord") == frozenset({OWNER})
    assert not slash_access.governed_slash_policy(runner, _source(STRANGER)).is_admin(STRANGER)


def test_an_owner_list_written_with_an_env_reference_names_no_bot_owner(home, monkeypatch):
    """As for ``users_from``: the table would not see the variable change. Base: the start's value."""
    from gateway import slash_access
    monkeypatch.setenv("OWNER_ID", OWNER)
    _write(home, owners=("${OWNER_ID}",))
    assert not slash_access.governed_slash_policy(_restart_runner(), _source(OWNER)).is_admin(OWNER)


@pytest.mark.asyncio
async def test_outside_governed_servers_the_gateways_own_lists_still_decide(home, monkeypatch):
    """Direct messages and servers without an entry keep the admin lists of the gateway's own config, as
    without access groups, whatever ``discord.allow_admin_from`` of config.yaml says now."""
    monkeypatch.setattr(access_groups, "SIGNATURE_INTERVAL_S", 0.0, raising=False)
    _write(home, owners=())
    runner = _restart_runner({**DM_EXTRA, "group_allow_admin_from": [OWNER]})
    assert await _say(runner, OWNER, "/restart", scope_id=None) == "restart-ran"
    assert await _say(runner, OWNER, "/restart", scope_id=OTHER_GUILD) == "restart-ran"


# --- the gate, the loop, the state reported ----------------------------------------------------------


@pytest.mark.asyncio
async def test_policy_is_offered_only_while_access_groups_is_set(home, monkeypatch):
    """Base: no ``/policy`` at all. Live: setting the first server needs no restart for the text
    command; Discord's menu is built from the same gate when the adapter connects."""
    from hermes_cli.commands import _is_gateway_available, _resolve_config_gates, gateway_help_lines, resolve_command
    monkeypatch.setattr(access_groups, "SIGNATURE_INTERVAL_S", 0.0, raising=False)  # the owners: the table's read
    _write(home, with_groups=False)
    runner = _runner()
    assert "policy" not in _resolve_config_gates()
    assert not _is_gateway_available(resolve_command("policy"), _resolve_config_gates())
    assert not any("/policy" in line for line in gateway_help_lines())
    assert await _say(runner, OWNER, "/policy status") == NOT_ENABLED

    _write(home)
    assert "policy" in _resolve_config_gates()
    assert any("/policy" in line for line in gateway_help_lines())
    assert "operators" in await _say(runner, OWNER, f"/policy status server={GUILD}", scope_id=None)
    assert access_groups.policy_config_path(runner) == home / "config.yaml"  # the file read_raw_config reads


@pytest.mark.asyncio
async def test_the_gateway_loop_stays_free_while_policy_reads_and_writes(home, check_passes, monkeypatch):
    """Reading, checking and writing a large config.yaml takes seconds; none of it runs on the loop."""
    import hermes_cli.config as config_module
    import hermes_cli.config_backend as backend
    loop_thread, threads = threading.get_ident(), []
    for module, name in ((config_module, "atomic_config_replace"), (config_module, "require_readable_config_before_write"),
                         (backend, "read_config_doc_readonly")):
        real = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *a, _real=real, **kw: (threads.append(threading.get_ident()),
                                                                         _real(*a, **kw))[1])
    monkeypatch.setattr(access_check, "check_restricted_profile", lambda home, *, platform, groups, **_kw: (
        threads.append(threading.get_ident()), CheckResult(ok=True))[1])
    _write(home)
    reply = await _say(_runner(), ADMIN, f"/policy group helpers roles={ROLE} profile=members")
    assert reply.startswith("Done") and len(threads) >= 4 and loop_thread not in threads


@pytest.mark.asyncio
async def test_policy_in_a_direct_message_looks_the_bot_owners_up_off_the_loop(home, monkeypatch):
    """Nothing else reads the table for a direct message: the owners are looked up on the command's
    thread, where a changed file may have its table built."""
    loop_thread, built = threading.get_ident(), []
    monkeypatch.setattr(access_groups, "SIGNATURE_INTERVAL_S", 0.0, raising=False)
    monkeypatch.setattr(access_groups, "_build", lambda *a, _real=access_groups._build, **kw: (
        built.append(threading.get_ident()), _real(*a, **kw))[1])
    _write(home)
    reply = await _say(_runner(), OWNER, f"/policy status server={GUILD}", scope_id=None)
    assert "operators" in reply and built and loop_thread not in built


@pytest.mark.asyncio
@pytest.mark.parametrize("moment", ["right-after-the-write", "while-it-builds", "after-the-interval"])
async def test_the_table_a_change_wrote_is_built_off_the_loop(home, check_passes, monkeypatch, moment):
    """``/policy`` builds the table of the file it wrote on its own thread and installs it: no message
    builds it on the event loop. A message arriving from the write until then reads the previous
    table, without reading the file or waiting for the lock the build's parse holds, for at most the
    interval the file is checked in (an edit always reached messages that late)."""
    import hermes_cli.config as config_module
    clock = {"now": time.monotonic()}
    monkeypatch.setattr(access_groups, "SIGNATURE_INTERVAL_S", 1.0)
    monkeypatch.setattr(access_groups, "_monotonic", lambda: clock["now"])
    _write(home)
    runner, member = _runner(), _source(MEMBER, roles={GUILD})
    assert access_groups.source_resolution(runner, member).profile == "members"
    loop, built, reached, read, waited = threading.get_ident(), [], threading.Event(), threading.Event(), []

    def hold():  # the command's thread stops until the member's message was read
        reached.set()
        waited.append(read.wait(5))

    def recorded(*args, _real=access_groups._build, **kwargs):
        built.append(threading.get_ident())
        if threading.get_ident() == loop or moment == "right-after-the-write":
            return _real(*args, **kwargs)
        if moment == "while-it-builds":
            with config_module._CONFIG_LOCK:  # as the build's parse holds it
                hold()
        else:
            hold()
        return _real(*args, **kwargs)

    def written(*args, _real=config_module.atomic_config_replace, **kwargs):
        result = _real(*args, **kwargs)
        if moment == "right-after-the-write":
            hold()
        return result

    monkeypatch.setattr(access_groups, "_build", recorded)
    monkeypatch.setattr(config_module, "atomic_config_replace", written)
    clock["now"] += 5  # the file is due for its next check

    async def member_writes():
        await asyncio.to_thread(reached.wait, 5)
        access_groups._CHECKED_AT.clear()  # due for a check (the command's own gate just read the file)
        clock["now"] += 2 if moment == "after-the-interval" else 0
        try:
            return access_groups.source_resolution(runner, member)
        finally:
            read.set()

    reply, during = await asyncio.gather(_say(runner, ADMIN, "/policy pause"), member_writes())
    assert reply.startswith("Done") and waited == [True]  # the message was read while the command held
    if moment == "after-the-interval":  # the reader no longer waits for it: it reads the file itself
        assert (during.refusal, built.count(loop)) == (access_groups.PAUSED, 1)
    else:
        assert (during.profile, built.count(loop)) == ("members", 0)  # base: built on the loop, paused
    assert access_groups.source_resolution(runner, member).refusal == access_groups.PAUSED
    assert built.count(loop) == (1 if moment == "after-the-interval" else 0)


@pytest.mark.asyncio
async def test_a_disabled_server_is_not_governed_from_the_next_message(home, monkeypatch):
    """``/policy disable`` replaced the file whole: the server it removed is not held as refused until
    the young file settles (as a server a half-written file lost is), its old allowlists decide at once."""
    import utils.files
    monkeypatch.setattr(utils.files, "mtime_is_racy", lambda _mtime_ns: True)  # the file stays young
    monkeypatch.setattr(access_groups, "SIGNATURE_INTERVAL_S", 0.0, raising=False)
    _write(home)
    runner = _runner()
    assert access_groups.server_policy(runner, "discord", GUILD) is not None

    assert (await _say(runner, OWNER, f"/policy disable confirm server={GUILD}", scope_id=None)).startswith("Done")

    assert access_groups.server_policy(runner, "discord", GUILD) is None


@pytest.mark.asyncio
async def test_a_server_admins_changes_are_paced_by_what_the_last_one_cost(home, check_passes, monkeypatch):
    """A change parses and rewrites the whole file, and the gateway's readers parse it again: a server
    admin's next change waits ``PACE`` times the processor time the last one took. Bot owners are not
    paced."""
    from gateway import slash_commands_policy
    clock = {"now": time.monotonic()}
    monkeypatch.setattr(slash_commands_policy, "PACE", 10.0, raising=False)
    monkeypatch.setattr(slash_commands_policy, "_PACED", {}, raising=False)
    monkeypatch.setattr(slash_commands_policy, "_monotonic", lambda: clock["now"], raising=False)
    _write(home)
    runner = _runner()
    assert (await _say(runner, ADMIN, "/policy pause")).startswith("Done")
    before = _digest(home)

    reply = await _say(runner, ADMIN, "/policy resume")
    assert reply.startswith("Wait ") and _digest(home) == before  # base: Done
    assert (await _say(runner, OWNER, f"/policy group helpers roles={ROLE} profile=members server={GUILD}",
                       scope_id=None)).startswith("Done")
    clock["now"] += 3600
    assert (await _say(runner, ADMIN, "/policy resume")).startswith("Done")
    assert _entry(home)["paused"] is False

    import hermes_cli.config as config_module
    writing, release = threading.Event(), threading.Event()

    def held(*args, _real=config_module.atomic_config_replace, **kwargs):
        writing.set()
        release.wait(5)
        return _real(*args, **kwargs)

    monkeypatch.setattr(config_module, "atomic_config_replace", held)
    clock["now"] += 3600

    async def second():  # sent while the first change is still being written
        await asyncio.to_thread(writing.wait, 5)
        try:
            return await _say(runner, ADMIN, "/policy group helpers remove")
        finally:
            release.set()

    first, during = await asyncio.gather(_say(runner, ADMIN, "/policy pause"), second())
    assert first.startswith("Done") and during.startswith("Your last change is still being written")


@pytest.mark.asyncio
async def test_a_command_reports_the_state_it_wrote(home, check_passes):
    """The table the gateway resolves with may read the file up to a second late; ``/policy`` answers
    from the file it wrote."""
    _write(home)
    runner = _runner()
    assert access_groups.server_policy(runner, "discord", GUILD) is not None  # the table is read now
    reply = await _say(runner, OWNER, f"/policy group helpers roles={ROLE} profile=members server={GUILD}",
                       scope_id=None)
    assert "helpers → members" in reply
    assert "helpers → members" in await _say(runner, OWNER, f"/policy status server={GUILD}", scope_id=None)


# --- what a write checks and keeps -----------------------------------------------------------------


def test_a_restricted_group_on_a_failing_profile_is_written_only_with_force(home):
    _write(home)
    before = _digest(home)
    reply = _cli(f"/policy group helpers roles={ROLE} profile=members server={GUILD}")
    assert "fails the baseline check" in reply and _digest(home) == before
    assert _cli(f"/policy group helpers roles={ROLE} profile=members force=true server={GUILD}").startswith("Done")
    assert _entry(home)["groups"][-1]["name"] == "helpers"


def test_a_restricted_group_on_the_bot_profile_is_written_only_with_force(home):
    """The bot's own profile fails the baseline check for a restricted group even when its settings
    pass: the bot's adapter reads some of them from its environment before config.yaml."""
    _write(home)
    config = yaml.safe_load((home / "config.yaml").read_text())
    config.update({"platform_toolsets": {"discord": []}, "platform_toolsets_exact": ["discord"],
                   "context_references": {"enabled": False}, "terminal": {"cwd": str(home / "workspace")},
                   "memory": {"provider": ""}})
    config["gateway"].update({"strict": True, "trust_recent_files": False, "media_delivery_caches": "none"})
    config["discord"]["history_backfill"] = False
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    before = _digest(home)
    reply = _cli(f"/policy group helpers roles={ROLE} profile=default server={GUILD}")
    assert "fails the baseline check" in reply and "R5" in reply and _digest(home) == before
    assert _cli(f"/policy group helpers roles={ROLE} profile=default force=true server={GUILD}").startswith("Done")


@pytest.mark.parametrize("assignment", [f"{PLUGIN}.limit=many", f"{PLUGIN}.scope={'x' * 600}", f"{PLUGIN}.key=lower",
                                        f"{PLUGIN}.nope=1", "unknown_plugin.a=1"])
def test_a_wrong_field_value_writes_nothing(home, check_passes, fields, assignment):
    _write(home)
    before = _digest(home)
    assert _cli(f"/policy field members {assignment} server={GUILD}").startswith("Not written")
    assert _digest(home) == before


def test_access_groups_set_by_the_managed_configuration_are_not_written(home, monkeypatch):
    from hermes_cli import managed_scope
    monkeypatch.setattr(managed_scope, "load_managed_config", lambda *a, **kw: {"gateway": {"access_groups": {
        "discord": {GUILD: {"groups": [OPERATORS]}}}}})
    _write(home)
    before = _digest(home)
    assert "managed configuration" in _cli(f"/policy pause server={GUILD}")
    assert _digest(home) == before


def test_status_names_a_platform_key_that_governs_nothing(home):
    _write(home)
    config = yaml.safe_load((home / "config.yaml").read_text())
    config["gateway"]["access_groups"]["Discord"] = config["gateway"]["access_groups"].pop("discord")
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    reply = _cli(f"/policy status server={GUILD}")
    assert "is not governed" in reply
    assert "Governs nothing: platform key 'Discord' names no platform (did you mean 'discord'?)." in reply


@pytest.mark.asyncio
async def test_a_server_admin_sees_no_key_naming_another_server(home):
    _write(home, servers={GUILD: {"groups": [OPERATORS, MEMBERS]}, OTHER_GUILD + " ": {"groups": [OPERATORS]}})
    owner = await _say(_runner(), OWNER, f"/policy status server={GUILD}", scope_id=None)
    admin = await _say(_runner(), ADMIN, f"/policy status server={GUILD}", scope_id=None)
    assert OTHER_GUILD in owner and "members" in admin and OTHER_GUILD not in admin


def test_a_server_id_is_ascii_digits(home):
    _write(home)
    assert _cli("/policy enable server=١٢").strip() == "server= takes a server id."


def test_a_package_managed_install_writes_nothing(home, check_passes, monkeypatch):
    import hermes_cli.config as config_module
    monkeypatch.setattr(config_module, "is_managed", lambda: True)
    _write(home)
    before = _digest(home)
    assert "managed" in _cli(f"/policy pause server={GUILD}")
    assert _digest(home) == before


def test_several_fields_and_a_new_group_with_fields_are_one_write(home, check_passes, fields, monkeypatch):
    import hermes_cli.config as config_module
    real, writes = config_module.atomic_config_replace, []
    monkeypatch.setattr(config_module, "atomic_config_replace", lambda p, d, **kw: (writes.append(p), real(p, d, **kw)))
    _write(home)
    assert _cli(f"/policy field members {PLUGIN}.scope=a {PLUGIN}.limit=2 server={GUILD}").startswith("Done")
    assert _cli(f"/policy group helpers users=5 profile=members {PLUGIN}.scope=a {PLUGIN}.limit=2 server={GUILD}"
                ).startswith("Done")
    assert len(writes) == 2


@pytest.mark.asyncio
async def test_the_cli_and_a_chat_write_the_same_file(home, check_passes):
    _write(home)
    original = (home / "config.yaml").read_bytes()
    command = f"/policy group helpers roles={ROLE} profile=members position=2 server={GUILD}"
    assert (await _say(_runner(), OWNER, command, scope_id=None)).startswith("Done")
    from_chat = (home / "config.yaml").read_bytes()
    (home / "config.yaml").write_bytes(original)
    assert _cli(command).startswith("Done")
    assert (home / "config.yaml").read_bytes() == from_chat != original


def test_the_cli_enables_a_server_for_the_bot_owners(home):
    _write(home, owners=())
    before = _digest(home)
    assert "lists no bot owner" in _cli(f"/policy enable server={OTHER_GUILD}") and _digest(home) == before
    assert _cli(f"/policy enable users={STRANGER} server={OTHER_GUILD}").startswith("Done")
    assert _entry(home, OTHER_GUILD) == {"paused": True, "groups": [
        {"name": "operators", "users": [STRANGER], "profile": "default", "restricted": False, "admin": True}]}
    _write(home)
    assert _cli(f"/policy enable server={OTHER_GUILD}").startswith("Done")
    assert _entry(home, OTHER_GUILD)["groups"][0]["users_from"] == ["allow_admin_from"]


@pytest.mark.parametrize("listed", ["1" * 21, "²"], ids=["21-digits", "superscript-two"])
def test_enable_writes_nothing_while_allow_admin_from_lists_no_id_users_from_expands(home, listed):
    """An operators group whose ``users_from`` names nobody would leave the server paused for good."""
    _write(home, owners=(listed,))
    before = _digest(home)
    assert "lists no bot owner" in _cli(f"/policy enable server={OTHER_GUILD}")
    assert _digest(home) == before


def test_two_writers_keep_both_changes(home, check_passes, monkeypatch):
    import hermes_cli.config as config_module
    real = config_module.atomic_config_replace

    def slow(path, data, **kw):
        time.sleep(0.3)  # health: allow HX013 -- two writes that overlap are what this test is about
        return real(path, data, **kw)

    monkeypatch.setattr(config_module, "atomic_config_replace", slow)
    _write(home)
    replies = []
    threads = [threading.Thread(target=lambda n=n: replies.append(
        run_cli(f"group g{n} roles={ROLE} profile=members server={GUILD}"))) for n in (1, 2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert all(r.startswith("Done") for r in replies)
    assert {g["name"] for g in _entry(home)["groups"]} == {"operators", "members", "g1", "g2"}


def test_a_change_another_writer_makes_meanwhile_is_kept(home, monkeypatch):
    """Another config writer (not ``/policy``) saves between ``/policy``'s read and its write: ``/policy``
    reads again instead of writing its older copy back."""
    _write(home)
    saved = []

    def check(home_, *, platform, groups, **_kw):
        if not saved:  # runs between /policy's read and its write
            config = yaml.safe_load((home / "config.yaml").read_text())
            config["model"] = {"default": "changed-meanwhile"}
            (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
            saved.append(True)
        return CheckResult(ok=True)

    monkeypatch.setattr(access_check, "check_restricted_profile", check)
    assert _cli(f"/policy group helpers roles={ROLE} profile=members server={GUILD}").startswith("Done")
    written = yaml.safe_load((home / "config.yaml").read_text())
    assert written["model"] == {"default": "changed-meanwhile"}
    assert written["gateway"]["access_groups"]["discord"][GUILD]["groups"][-1]["name"] == "helpers"


def test_a_write_failing_midway_leaves_the_file_as_it_was(home, check_passes, monkeypatch):
    import utils.files

    real_dump = utils.files._roundtrip_dump

    def broken(path, yaml_rt, config, **kw):
        class Half:
            def dump(self, data, stream):
                stream.write("gateway:\n  access_groups: {")
                raise OSError("disk full")
        return real_dump(path, Half(), config, **kw)

    monkeypatch.setattr(utils.files, "_roundtrip_dump", broken)
    _write(home)
    before = _digest(home)
    assert "nothing was changed" in _cli(f"/policy pause server={GUILD}")
    assert _digest(home) == before


def test_resolve_command_names_the_cores_policy_and_no_plugin_command(monkeypatch):
    """Plugins detect the core's ``/policy`` with the published ``resolve_command``."""
    import json

    from hermes_cli import plugins
    from hermes_cli.commands import resolve_command
    monkeypatch.setattr(plugins, "get_plugin_commands", lambda: {"guild-policy": {"description": "x"}})
    assert resolve_command("policy").gateway_config_gate == "gateway.access_groups"
    assert resolve_command("guild-policy") is None
    api = json.loads((Path(__file__).resolve().parents[2] / "hermes_cli/data/plugin_api.json").read_text())
    assert any("hermes_cli.commands:resolve_command" in g["entries"] for g in api["groups"])


# --- /approve always is the bot owners' in a governed server -----------------------------------------

@pytest.fixture
def commands_table(monkeypatch):
    """The table of ``tests/gateway/test_access_groups_commands.py`` (an admin group, a role group)."""
    from approval import gate
    monkeypatch.setattr(access_groups, "source_resolution", lambda runner, source: commands_suite._resolution(source))
    monkeypatch.setattr(access_groups, "server_policy", lambda runner, platform, scope_id, **_: commands_suite.POLICY
                        if (platform, scope_id) == ("discord", commands_suite.GUILD) else None)
    monkeypatch.setattr(access_groups, "current_access", commands_suite._current_access)
    monkeypatch.setattr(access_groups, "bot_owner_ids", commands_suite._owners)
    gate._gateway_queues.clear()
    yield
    gate._gateway_queues.clear()


def _thread(user_id, scope_id=None):
    """A message in thread ``t1`` of chat ``222``: everyone there shares one session."""
    return SessionSource(platform=Platform.DISCORD, chat_id="222", chat_type="group", thread_id="t1",
                         scope_id=scope_id or commands_suite.GUILD, user_id=user_id, user_name=f"name-{user_id}")


def _pending_in(runner, requester, scope_id):
    """An approval raised in *requester*'s turn in server *scope_id*, its card shown whole; and the
    session key the chat's ``/approve`` answers."""
    from approval import gate as approval_mod
    from approval.gateway_wait import _ApprovalEntry
    from gateway.session_context import clear_session_vars, set_session_vars

    source = _thread(requester, scope_id)
    key = runner._session_key_for_source(source)
    tokens = set_session_vars(platform="discord", user_id=requester, user_name=source.user_name, chat_type="group",
                              session_key=key, access_source=source)
    try:
        entry = _ApprovalEntry({"command": "rm -rf build"})
    finally:
        clear_session_vars(tokens)
    approval_mod._gateway_queues.setdefault(key, []).append(entry)
    approval_mod.restrict_gateway_approval_card_to_deny(key, entry.data["request_id"], restricted=False)
    return entry, key


@pytest.mark.asyncio
@pytest.mark.parametrize("typed", ["/approve always", "always"], ids=["slash", "bare-word"])
async def test_only_a_bot_owner_approves_always_by_text(commands_table, monkeypatch, typed):
    """Base: a server admin's typed ``always`` adds the command to the host's allowlist, as the card's
    button already refuses. The bare word reaches the same handler while the agent waits."""
    from approval.gate import resolve_gateway_approval
    extra = {"allow_admin_from": [commands_suite.OWNER]}
    commands_suite.write_approvers(commands_suite.DEFAULT)
    commands_suite._bot_ref(monkeypatch, extra)
    runner = commands_suite._bot(extra)
    runner._delivery_adapter_for = lambda source: None
    resolved = []
    monkeypatch.setattr("approval.gate.resolve_gateway_approval",
                        lambda key, choice, **kw: resolved.append(choice) or resolve_gateway_approval(key, choice, **kw))
    entry, key = _pending_in(runner, commands_suite.MEMBER, commands_suite.GUILD)

    async def say(user):
        event = commands_suite._event(typed, _thread(user))
        if typed.startswith("/"):
            return await runner._handle_message(event)
        return await runner._route_plaintext_approval_while_busy(event, key)

    await say(commands_suite.ADMIN)
    assert resolved == [] and not entry.event.is_set()
    await say(commands_suite.OWNER)
    assert resolved == ["always"] and entry.event.is_set()


@pytest.mark.asyncio
async def test_approve_always_by_text_in_an_ungoverned_server_is_as_before(commands_table, monkeypatch):
    extra = {"allow_admin_from": [commands_suite.OWNER]}
    commands_suite.write_approvers(commands_suite.DEFAULT)
    commands_suite._bot_ref(monkeypatch, extra)
    runner = commands_suite._bot({})
    entry, _key = _pending_in(runner, commands_suite.MEMBER, commands_suite.OTHER_GUILD)
    await runner._handle_message(commands_suite._event("/approve always", _thread(commands_suite.PEER, commands_suite.OTHER_GUILD)))
    assert entry.event.is_set()
