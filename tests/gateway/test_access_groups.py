"""``gateway.access_groups``: a governed server's message runs in the profile of the first group
that matches its sender, or it is dropped; the table is read live from config.yaml.

Everything goes through the real ingress: a Discord-platform adapter's ``build_source`` (which
stamps the profile) and the runner's ``_handle_message`` (whose gate drops a refused source), with
config.yaml in a temporary ``HERMES_HOME``. A restricted group runs only in a profile passing the
baseline check (``gateway.access_check``, tested on its own); tests that need one admitted patch it.
"""

import weakref
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import hermes_yaml as yaml
from gateway import access_check, access_groups
from gateway.access_check import CheckResult
from gateway.config import Platform, load_gateway_config
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.event import MessageEvent
from gateway.profile_routing import ProfileRouteRejected
from gateway.run import GatewayRunner

GUILD, OTHER_GUILD = "100000000000000001", "100000000000000009"
OWNER, MEMBER, MOD, STRANGER = "200000000000000002", "300000000000000003", "400000000000000004", "500000000000000005"
MOD_ROLE = "600000000000000006"
EVERYONE = GUILD  # a server's id is its @everyone role

OPERATORS = {"name": "operators", "users": [OWNER], "profile": "default", "restricted": False, "admin": True}
MODS = {"name": "moderators", "roles": [MOD_ROLE], "profile": "mods"}
MEMBERS = {"name": "members", "roles": [EVERYONE], "profile": "members"}


class _Adapter(BasePlatformAdapter):
    pass


_Adapter.__abstractmethods__ = frozenset()  # type: ignore[attr-defined]


@pytest.fixture
def home(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    for var in ("DISCORD_ALLOWED_USERS", "DISCORD_ALLOWED_ROLES", "DISCORD_ALLOW_ALL_USERS",
                "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS"):
        monkeypatch.delenv(var, raising=False)
    from hermes_cli.plugins import discover_plugins
    discover_plugins()  # Discord's registry entry declares the access-group seam
    served = [(name, hermes_home if name == "default" else hermes_home / "profiles" / name)
              for name in ("default", "members", "mods")]
    with patch("hermes_cli.profiles.profiles_to_serve", return_value=served):
        yield hermes_home


@pytest.fixture(autouse=True)
def _fresh_log_state(monkeypatch):
    """Refusals are logged once per change of state; each test starts from none."""
    from collections import OrderedDict
    monkeypatch.setattr(access_groups, "_STATES", OrderedDict(), raising=False)
    monkeypatch.setattr(access_groups, "_SENDERS", OrderedDict(), raising=False)
    monkeypatch.setattr(access_groups, "_CHECKED_ROLES", OrderedDict(), raising=False)  # no earlier role lookup
    monkeypatch.setattr(access_groups, "SIGNATURE_INTERVAL_S", 0.0, raising=False)  # each step sees the file it just wrote


@pytest.fixture
def check_passes(monkeypatch):
    """Stand-in for the baseline check: every restricted profile passes."""
    monkeypatch.setattr(access_check, "check_restricted_profile",
                        lambda home, *, platform, groups, **_kw: CheckResult(ok=True))


def _write(home, groups=None, *, entry=None, guild=GUILD, platform="discord", top=None, **gateway):
    """config.yaml with one governed server (``entry`` replaces the whole server entry)."""
    server = entry if entry is not None else {"groups": groups}
    config = {"gateway": {"multiplex_profiles": True, **gateway, "access_groups": {platform: {guild: server}}}}
    (home / "config.yaml").write_text(yaml.safe_dump({**config, **(top or {})}), encoding="utf-8")


def _runner():
    runner = MagicMock(spec=GatewayRunner)
    runner.config = load_gateway_config()
    for name in ("_profile_name_for_source", "_hm_admit_event", "_canonicalize", "_resolve_profile_home_for_source"):
        setattr(runner, name, getattr(GatewayRunner, name).__get__(runner))
    runner._transport_owner = lambda _source: None
    runner._owning_profile = lambda _adapter, _platform: (True, None)
    runner._primary_profile_name = "default"
    runner._startup_restore_in_progress = False
    runner._hm_pre_gateway_dispatch_hook = AsyncMock(return_value=None)  # an admitted event stops here
    return runner


def _inbound(runner, user_id, *, roles=None, guild=GUILD, platform=Platform.DISCORD, owner_profile=None,
             chat_type="group", is_bot=False):
    adapter = _Adapter.__new__(_Adapter)
    adapter.platform, adapter.gateway_runner = platform, runner
    adapter.set_owner_profile(owner_profile)
    return adapter.build_source(chat_id="700000000000000007", chat_type=chat_type, user_id=user_id,
                                guild_id=guild if chat_type != "dm" else None, is_bot=is_bot,
                                sender_role_ids=frozenset(roles) if roles is not None else None)


def _profile(runner, user_id, **kw):
    """The profile the message runs in, or ``"refused"``."""
    source = _inbound(runner, user_id, **kw)
    return "refused" if source.profile_route_rejected else source.profile


async def _dropped(runner, source) -> bool:
    """The runner's ingress gate drops *source* (nothing reaches dispatch)."""
    runner._hm_pre_gateway_dispatch_hook.reset_mock()
    result = await GatewayRunner._handle_message(runner, MessageEvent(text="hi", source=source))
    return result is None and not runner._hm_pre_gateway_dispatch_hook.await_count


def test_each_sender_runs_in_its_first_matching_groups_profile(home, check_passes):
    _write(home, [OPERATORS, MODS, MEMBERS])
    runner = _runner()

    assert _profile(runner, OWNER, roles={EVERYONE}) == "default"
    assert _profile(runner, MOD, roles={EVERYONE, MOD_ROLE}) == "mods"
    assert _profile(runner, MEMBER, roles={EVERYONE}) == "members"
    _write(home, [OPERATORS, MEMBERS, MODS])  # first match wins, no specificity
    assert _profile(runner, MOD, roles={EVERYONE, MOD_ROLE}) == "members"


@pytest.mark.asyncio
@pytest.mark.parametrize(("groups", "server", "sender", "roles"), [
    pytest.param([OPERATORS, MEMBERS], {}, STRANGER, set(), id="no-group-matches"),
    pytest.param([OPERATORS, MEMBERS], {"paused": True}, MEMBER, {EVERYONE}, id="paused-non-admin"),
    pytest.param([OPERATORS, {**MEMBERS, "restricted": False}], {}, OWNER, set(), id="invalid-entry"),
    pytest.param([{**OPERATORS, "profile": "gone"}], {}, OWNER, set(), id="profile-not-served"),
    pytest.param([OPERATORS, MEMBERS], {}, MEMBER, None, id="role-group-roles-unknown"),
])
async def test_a_refused_sender_is_dropped_never_run_in_the_bot_profile(home, check_passes, groups, server,
                                                                        sender, roles):
    _write(home, entry={"groups": groups, **server})
    runner = _runner()

    source = _inbound(runner, sender, roles=roles)

    assert (source.profile, source.profile_route_rejected) == (None, True)  # base: bot profile, admitted
    assert await _dropped(runner, source)


def test_a_paused_server_admits_its_admin_groups_wherever_listed(home, check_passes):
    _write(home, entry={"paused": True, "groups": [MEMBERS, OPERATORS]})
    runner = _runner()

    assert _profile(runner, OWNER, roles={EVERYONE}) == "default"
    assert _profile(runner, MEMBER, roles={EVERYONE}) == "refused"


def test_without_multiplexing_only_a_group_of_the_bot_profile_runs(home, check_passes):
    _write(home, [OPERATORS, MEMBERS], multiplex_profiles=False)
    runner = _runner()
    runner._primary_profile_name = "default"

    assert (_inbound(runner, OWNER).profile, _inbound(runner, OWNER).profile_route_rejected) == (None, False)
    assert _profile(runner, MEMBER, roles={EVERYONE}) == "refused"


def test_a_restricted_group_is_refused_until_its_profile_passes_and_others_keep_running(home, monkeypatch, caplog):
    _write(home, [OPERATORS, MEMBERS])
    runner = _runner()

    # The members profile has no config.yaml: it fails the baseline check (R1).
    assert _profile(runner, MEMBER, roles={EVERYONE}) == "refused"
    assert _profile(runner, OWNER) == "default"

    failing = CheckResult(ok=False, findings=("R3 context_references.enabled: not false",))
    monkeypatch.setattr(access_check, "check_restricted_profile", lambda home, *, platform, groups, **_kw: failing)
    _write(home, [OPERATORS, MEMBERS])
    caplog.clear()
    assert _profile(runner, MEMBER, roles={EVERYONE}) == "refused"
    assert _profile(runner, MEMBER, roles={EVERYONE}) == "refused"
    refusals = [r for r in caplog.records if "fails the baseline check" in r.getMessage()]
    assert len(refusals) == 1 and "R3 context_references.enabled" in refusals[0].getMessage()
    _write(home, entry={"enforce_checks": False, "groups": [OPERATORS, MEMBERS]})  # a warning, not a refusal
    assert _profile(runner, MEMBER, roles={EVERYONE}) == "members"
    unjudged = CheckResult(ok=False, findings=("R1 config.yaml: unreadable",), waivable=None)
    monkeypatch.setattr(access_check, "check_restricted_profile", lambda home, *, platform, groups, **_kw: unjudged)
    assert _profile(runner, MEMBER, roles={EVERYONE}) == "refused"  # only waivable=True turns into a warning


def test_the_check_is_asked_about_the_matched_group_alone(home, monkeypatch):
    """...and told whether that group's profile owns the receiving bot."""
    seen = []

    def check(home, *, platform, groups, receiving_bot_profile=None):
        seen.append((home.name, platform, [group.name for group in groups], receiving_bot_profile))
        return CheckResult(ok=True)

    monkeypatch.setattr(access_check, "check_restricted_profile", check)
    regulars = {"name": "regulars", "users": [STRANGER], "profile": "default"}
    _write(home, [OPERATORS, MODS, regulars, MEMBERS])

    assert _profile(_runner(), MEMBER, roles={EVERYONE}) == "members"
    assert seen == [("members", "discord", ["members"], False)]
    seen.clear()
    assert _profile(_runner(), STRANGER, roles={EVERYONE}) == "default"
    assert seen == [(".hermes", "discord", ["regulars"], True)]


def test_a_change_applies_to_the_next_message_without_a_restart(home):
    _write(home, [OPERATORS])
    runner = _runner()
    assert _profile(runner, STRANGER) == "refused"

    _write(home, [OPERATORS, {"name": "guests", "users": [STRANGER], "profile": "members", "restricted": False}])

    assert _profile(runner, STRANGER) == "members"


@pytest.mark.parametrize("case", ["unchanged", "rewritten-in-the-same-tick", "unreadable-while-young"])
def test_a_file_that_settles_is_built_again_only_when_its_bytes_changed(home, monkeypatch, case):
    """The loader signs a file changed in the last two seconds with a digest of its bytes and drops it
    once the file settles. The table built meanwhile is kept for the same bytes (no second build on the
    message path per change), and built again when a same-size rewrite in the same clock tick (a coarse
    filesystem clock) changed them, or when the file could not be read then (a retry, not kept)."""
    import sys
    import time
    import utils
    import utils.files
    from hermes_cli import config_effective
    real, tick, racy = utils.file_signature, time.time_ns(), {"now": True}
    frozen = lambda st: (tick, *real(st)[1:3], tick)  # one frozen mtime/ctime tick
    for module in [utils, *(m for m in list(sys.modules.values()) if getattr(m, "file_signature", None) is real)]:
        monkeypatch.setattr(module, "file_signature", frozen)
    monkeypatch.setattr(utils.files, "mtime_is_racy", lambda _mtime_ns: racy["now"])
    _write(home, [OPERATORS])
    runner = _runner()
    assert _profile(runner, OWNER) == "default"
    if case != "unchanged":  # same size, same inode, same tick: only the digest tells the bytes apart
        _write(home, [{**OPERATORS, "users": [STRANGER]}])
    if case == "unreadable-while-young":
        def unreadable(*_args, **_kwargs):
            raise PermissionError("config.yaml")
        with monkeypatch.context() as patched:
            patched.setattr(config_effective, "load_user_config_effective", unreadable)
            assert _profile(runner, OWNER) == "refused" and "cannot be read" in access_groups.table_error(runner)
    builds = []
    monkeypatch.setattr(access_groups, "_build", lambda *a, _real=access_groups._build, **kw: builds.append(1)
                        or _real(*a, **kw))

    racy["now"] = False
    changed = case != "unchanged"
    assert _profile(runner, OWNER) == ("refused" if changed else "default")
    assert _profile(runner, STRANGER) == ("default" if changed else "refused")
    assert len(builds) == (1 if changed else 0)  # base: built again once the file settled


@pytest.mark.asyncio
async def test_a_file_that_stops_parsing_keeps_its_servers_refused(home):
    _write(home, [OPERATORS])
    runner = _runner()
    assert _profile(runner, OWNER) == "default"
    good = (home / "config.yaml").read_text(encoding="utf-8")

    (home / "config.yaml").write_text(good + "gateway: [unclosed\n", encoding="utf-8")

    source = _inbound(runner, OWNER)
    assert source.profile_route_rejected is True  # the loader's last good copy would admit
    assert await _dropped(runner, source)
    assert "cannot be read" in access_groups.table_error(runner)
    assert _profile(runner, OWNER, guild=OTHER_GUILD) is None  # never governed: today's path
    (home / "config.yaml").write_text(good, encoding="utf-8")
    assert _profile(runner, OWNER) == "default" and access_groups.table_error(runner) is None


@pytest.mark.parametrize("fault", ["deleted", "unreadable"])
def test_a_file_that_disappears_or_cannot_be_read_keeps_its_servers_refused(home, monkeypatch, fault):
    _write(home, [OPERATORS])
    runner = _runner()
    assert _profile(runner, OWNER) == "default"
    good = (home / "config.yaml").read_text(encoding="utf-8")

    def unreadable(_path, **_kw):
        raise PermissionError("config.yaml")

    with monkeypatch.context() as patched:
        if fault == "deleted":  # a rename-then-write editor, a moved file
            (home / "config.yaml").unlink()
        else:
            patched.setattr("hermes_cli.config._load_config_cache_sig", unreadable)

        assert _profile(runner, OWNER) == "refused"  # base: ungoverned, the classic path decides
        assert "cannot be read" in access_groups.table_error(runner)
        assert _profile(runner, OWNER, guild=OTHER_GUILD) is None
    (home / "config.yaml").write_text(good, encoding="utf-8")
    assert _profile(runner, OWNER) == "default"


@pytest.mark.parametrize("fault", ["does-not-parse", "section-not-a-mapping", "read-error"])
def test_a_gateway_whose_first_read_of_the_file_fails_refuses_every_server(home, monkeypatch, caplog, fault):
    """No table of the file was read yet, so which servers it governs is unknown: every server of every
    platform refuses until the file can be read, with one warning, and no one is a bot owner. Direct
    messages keep their path."""
    import errno
    from hermes_cli import config_effective
    _write(home, [OPERATORS])
    good = (home / "config.yaml").read_text(encoding="utf-8")
    runner = _runner()

    def unreadable(*_args, **_kwargs):
        raise OSError(errno.EIO, "Input/output error")

    with monkeypatch.context() as patched:
        if fault == "does-not-parse":
            (home / "config.yaml").write_text(good + "gateway: [unclosed\n", encoding="utf-8")
        elif fault == "section-not-a-mapping":
            (home / "config.yaml").write_text("gateway:\n  multiplex_profiles: true\n  access_groups: []\n",
                                              encoding="utf-8")
        else:
            patched.setattr(config_effective, "load_user_config_effective", unreadable)

        assert _profile(runner, OWNER) == "refused"  # base: not governed, the classic path decides
        assert _profile(runner, OWNER, guild=OTHER_GUILD) == "refused"
        assert _profile(runner, OWNER, platform=Platform.TELEGRAM) == "refused"
        assert _profile(runner, OWNER, chat_type="dm") is None
        assert "cannot be read" in access_groups.table_error(runner)
        assert access_groups.bot_owner_ids(runner, "discord") == frozenset()
        assert len([r for r in caplog.records if r.levelname == "WARNING" and "every server" in r.getMessage()]) == 1
    (home / "config.yaml").write_text(good, encoding="utf-8")
    assert (_profile(runner, OWNER), _profile(runner, OWNER, guild=OTHER_GUILD)) == ("default", None)


def test_a_file_that_does_not_parse_and_names_the_key_only_in_a_comment_governs_nothing(home):
    """The shipped template spells ``access_groups`` in a comment: an installation without access groups
    whose config.yaml does not parse when the gateway starts keeps its own allowlists."""
    (home / "config.yaml").write_text("gateway:\n  multiplex_profiles: true\n", encoding="utf-8")
    runner = _runner()
    (home / "config.yaml").write_text(
        "gateway:\n  multiplex_profiles: true\n  # access_groups:\n  routes: [unclosed\n", encoding="utf-8")

    assert _profile(runner, OWNER) is None and _profile(runner, OWNER, platform=Platform.TELEGRAM) is None
    assert access_groups.table_error(runner) is None


def test_a_platform_key_of_the_wrong_shape_refuses_that_platforms_servers_alone(home, caplog):
    config = {"gateway": {"multiplex_profiles": True, "access_groups": {
        "discord": {GUILD: {"groups": [OPERATORS]}}, "telegram": []}}}
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    runner = _runner()

    assert (_profile(runner, OWNER), _profile(runner, STRANGER)) == ("default", "refused")  # base: not governed
    assert _profile(runner, OWNER, guild=OTHER_GUILD) is None
    assert _profile(runner, OWNER, platform=Platform.TELEGRAM) == "refused"
    assert access_groups.table_error(runner) is None
    assert len([r for r in caplog.records if r.levelname == "WARNING" and "telegram" in r.getMessage()]) == 1


@pytest.mark.parametrize("fault", ["read-error", "does-not-parse"])
def test_a_read_error_is_retried_and_a_file_that_does_not_parse_waits_for_its_next_change(home, monkeypatch, fault):
    import errno
    import utils.files
    from hermes_cli import config_effective
    monkeypatch.setattr(utils.files, "mtime_is_racy", lambda _mtime_ns: False)  # signatures stay as written
    _write(home, [OPERATORS])
    good = (home / "config.yaml").read_text(encoding="utf-8")
    runner = _runner()
    assert _profile(runner, OWNER) == "default"
    reads, failures = [], [1 if fault == "read-error" else 0]
    real = config_effective.load_user_config_effective

    def load(*args, **kwargs):
        reads.append(1)
        if failures[0]:
            failures[0] -= 1
            raise OSError(errno.EMFILE, "Too many open files")
        return real(*args, **kwargs)

    monkeypatch.setattr(config_effective, "load_user_config_effective", load)
    if fault == "read-error":
        _write(home, [OPERATORS, {"name": "guests", "users": [STRANGER], "profile": "members", "restricted": False}])
    else:
        (home / "config.yaml").write_text(good + "gateway: [unclosed\n", encoding="utf-8")

    assert _profile(runner, OWNER) == "refused"
    later = (_profile(runner, OWNER), _profile(runner, STRANGER))
    if fault == "read-error":  # the file as it was is read again at the next check
        assert later == ("default", "members") and len(reads) == 2  # base: refused until the file changes
    else:  # broken until it changes: not parsed at every check
        assert later == ("refused", "refused") and len(reads) == 1


@pytest.mark.parametrize("torn", ["", "gateway:\n  multiplex_profiles: true\n"], ids=["emptied", "cut-short"])
def test_a_server_a_young_file_no_longer_lists_stays_refused_until_the_file_settles(home, monkeypatch, torn):
    """An in-place writer empties config.yaml, then writes it again: a check in between parses a file
    without the entry. While the file is young (the loader signs it with a digest of its bytes) the
    server stays governed and refused, its profiles restricted; once the file settled without the
    entry (the same bytes, only older), the server is not governed."""
    import utils.files
    racy = {"now": True}
    monkeypatch.setattr(utils.files, "mtime_is_racy", lambda _mtime_ns: racy["now"])
    _write(home, [OPERATORS, MEMBERS])
    good = (home / "config.yaml").read_text(encoding="utf-8")
    runner = _runner()
    assert _profile(runner, OWNER) == "default"

    (home / "config.yaml").write_text(torn, encoding="utf-8")

    assert _profile(runner, OWNER) == "refused"  # base: not governed, the classic path decides
    assert "settles" in access_groups.server_policy(runner, "discord", GUILD).error
    assert access_groups.table_error(runner) is None and access_groups.restricted_profiles(runner) == {"members"}
    (home / "config.yaml").write_text(good, encoding="utf-8")  # the writer finished
    assert _profile(runner, OWNER) == "default"
    (home / "config.yaml").write_text(torn, encoding="utf-8")
    assert _profile(runner, OWNER) == "refused"
    racy["now"] = False  # the file settled without the entry
    assert _profile(runner, OWNER) is None


def test_a_launch_home_other_than_the_root_reads_the_root_under_multiplexing(home, monkeypatch):
    profile_home = home / "profiles" / "coder"
    profile_home.mkdir(parents=True)
    _write(home, [OPERATORS])
    (profile_home / "config.yaml").write_text(yaml.safe_dump({"gateway": {"multiplex_profiles": False}}),
                                              encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    runner = _runner()
    runner.config = load_gateway_config()

    runner.config.multiplex_profiles = True
    assert _profile(runner, STRANGER) == "refused"  # the root's groups govern
    runner.config.multiplex_profiles = False
    assert _profile(runner, STRANGER) is None  # a standalone gateway reads its own home's file


def test_users_from_names_the_bot_owners_in_every_server(home):
    owners_group = {"name": "operators", "users_from": ["allow_admin_from"], "profile": "default",
                    "restricted": False, "admin": True}
    _write(home, [owners_group], top={"discord": {"allow_admin_from": [OWNER]}})
    runner = _runner()

    assert _profile(runner, OWNER) == "default"
    assert _profile(runner, STRANGER) == "refused"
    assert access_groups.admin_ids(access_groups.server_policy(runner, "discord", GUILD)) == {OWNER}
    _write(home, [owners_group], top={"discord": {"allow_admin_from": f"{STRANGER}, *"}})
    assert (_profile(runner, OWNER), _profile(runner, STRANGER)) == ("refused", "default")
    _write(home, [owners_group])  # an empty list names nobody
    assert _profile(runner, OWNER) == "refused"
    _write(home, [{**owners_group, "users_from": ["group_allow_admin_from"]}], top={"discord": {"allow_admin_from": [OWNER]}})
    assert _profile(runner, OWNER) == "refused"
    _write(home, [owners_group], top={"discord": {"allow_admin_from": int(OWNER)}})  # a single id
    assert _profile(runner, OWNER) == "default"


def test_users_from_names_nobody_when_the_owner_list_uses_an_env_reference(home, monkeypatch):
    monkeypatch.setenv("OWNER_ID", OWNER)
    owners_group = {"name": "operators", "users_from": ["allow_admin_from"], "profile": "default",
                    "restricted": False, "admin": True}
    _write(home, [owners_group], top={"discord": {"allow_admin_from": ["${OWNER_ID}"]}})
    runner = _runner()

    assert _profile(runner, OWNER) == "refused"  # the table would not see OWNER_ID change
    assert access_groups.admin_ids(access_groups.server_policy(runner, "discord", GUILD)) == frozenset()


def test_an_env_reference_invalidates_the_entry(home, monkeypatch):
    monkeypatch.setenv("OWNER_ID", OWNER)
    _write(home, [{**OPERATORS, "users": ["${OWNER_ID}"]}])
    runner = _runner()

    assert _profile(runner, OWNER) == "refused"  # the loader expands it; the table would never see a change
    assert "${...}" in access_groups.server_policy(runner, "discord", GUILD).error


def test_an_env_reference_in_the_managed_layer_invalidates_the_entry(home, tmp_path, monkeypatch):
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(yaml.safe_dump({"gateway": {"access_groups": {"discord": {
        GUILD: {"groups": [{**OPERATORS, "users": ["${OWNER_ID}"]}]}}}}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("OWNER_ID", OWNER)
    (home / "config.yaml").write_text(yaml.safe_dump({"gateway": {"multiplex_profiles": True}}), encoding="utf-8")
    runner = _runner()

    assert _profile(runner, OWNER) == "refused"
    assert "${...}" in access_groups.server_policy(runner, "discord", GUILD).error


def test_a_platform_without_the_seam_refuses_its_listed_servers(home, monkeypatch):
    from gateway.platform_registry import platform_registry
    _write(home, [OPERATORS])
    runner = _runner()
    monkeypatch.setattr(platform_registry.get("discord"), "access_groups", False)  # a plugin replaced Discord

    assert _profile(runner, OWNER) == "refused"
    assert _profile(runner, OWNER, guild=OTHER_GUILD) is None
    monkeypatch.setattr(platform_registry.get("discord"), "access_groups", "yes")  # only True declares it
    assert _profile(runner, OWNER) == "refused"


def test_bots_and_webhooks_pass_only_a_group_naming_their_id(home, check_passes):
    bot = "800000000000000008"
    _write(home, [OPERATORS, MEMBERS])
    runner = _runner()
    assert _profile(runner, bot, roles={EVERYONE}, is_bot=True) == "refused"

    _write(home, [OPERATORS, {"name": "bots", "users": [bot], "profile": "members"}, MEMBERS])

    assert _profile(runner, bot, roles={EVERYONE}, is_bot=True) == "members"


@pytest.mark.parametrize(("entry", "problem"), [
    pytest.param({"groups": []}, "groups must list", id="no-groups"),
    pytest.param("not a mapping", "not a mapping", id="not-a-mapping"),
    pytest.param({"groups": [OPERATORS], "pause": True}, "unknown key 'pause'", id="unknown-server-key"),
    pytest.param({"groups": [OPERATORS], "paused": "yes"}, "paused must be true or false", id="paused-not-bool"),
    pytest.param({"groups": [OPERATORS] * 2}, "listed twice", id="duplicate-name"),
    pytest.param({"groups": [{**OPERATORS, "name": "Ops!"}]}, "name must match", id="bad-name"),
    pytest.param({"groups": [{**OPERATORS, "users": ["@me"]}]}, "numeric ids", id="non-numeric-user"),
    pytest.param({"groups": [{**OPERATORS, "users": OWNER}]}, "numeric ids", id="users-not-a-list"),
    pytest.param({"groups": [{"name": "x", "profile": "members"}]}, "lists no users", id="nobody"),
    pytest.param({"groups": [{**MEMBERS, "restricted": False}]}, "is restricted", id="role-unrestricted"),
    pytest.param({"groups": [{**MEMBERS, "admin": True}]}, "admin group", id="role-admin"),
    pytest.param({"groups": [{**OPERATORS, "restricted": True}]}, "admin group", id="restricted-admin"),
    pytest.param({"groups": [{**MEMBERS, "prompt": "x" * 4001}]}, "prompt", id="prompt-too-long"),
    pytest.param({"groups": [{**MEMBERS, "profile": "../etc"}]}, "profile must name", id="bad-profile"),
    pytest.param({"groups": [{**MEMBERS, "fields": ["x"]}]}, "fields must map", id="fields-not-a-mapping"),
    pytest.param({"groups": [{**MEMBERS, "users_from": ["everyone"]}]}, "users_from", id="users-from-unknown"),
    pytest.param({"groups": [MEMBERS, {**MODS, "profile": "members", "prompt": "other"}]},
                 "different prompt or fields", id="same-profile"),
    pytest.param({"groups": [{**OPERATORS, "users": ["${OWNER}"]}]}, "${...}", id="env-reference"),
    pytest.param({"groups": [{**OPERATORS, "colour": "red"}]}, "unknown key 'colour'", id="unknown-group-key"),
    pytest.param({"groups": [dict(OPERATORS, name=f"g{i}", users=[str(10 ** 17 + i)]) for i in range(33)]},
                 "groups must list", id="more-than-32"),
])
def test_an_entry_breaking_a_rule_is_invalid(entry, problem):
    policy = access_groups.parse_server("discord", GUILD, entry)
    assert problem in (policy.error or "") and policy.groups == ()


def test_the_recipe_entry_is_valid():
    entry = {"paused": False, "enforce_checks": True, "groups": [
        OPERATORS, {**MODS, "prompt": "You answer moderators."},
        {**MEMBERS, "users": [10 ** 17 + 1], "fields": {"kb_memory": {"write_scope": "s1"}}},
        {"name": "owners", "users_from": ["allow_admin_from"], "profile": "ops", "restricted": False, "admin": True}]}

    policy = access_groups.parse_server("discord", int(GUILD), entry)

    assert policy.error is None and policy.scope_id == GUILD
    assert [g.name for g in policy.groups] == ["operators", "moderators", "members", "owners"]
    assert policy.groups[2].users == {str(10 ** 17 + 1)} and policy.groups[2].restricted
    assert access_groups.admin_ids(policy) == {OWNER}


def test_restricted_profiles_outlast_a_file_that_stops_parsing(home):
    _write(home, [OPERATORS, MODS, MEMBERS])
    assert access_groups.restricted_profiles() == {"mods", "members"}

    (home / "config.yaml").write_text("gateway: [unclosed\n", encoding="utf-8")

    assert access_groups.restricted_profiles() == {"mods", "members"}
    _write(home, [OPERATORS, {**MEMBERS, "admin": True}])  # invalid: its profiles still count
    assert access_groups.restricted_profiles() == {"members"}


# --- invariants: what is not a governed server's message behaves as before -------------------


def test_ungoverned_servers_dms_other_platforms_and_secondary_bots_route_as_before(home, check_passes):
    route = {"name": "other", "platform": "discord", "guild_id": OTHER_GUILD, "profile": "mods"}
    _write(home, [OPERATORS, MEMBERS], profile_routes=[route])
    runner = _runner()

    assert _profile(runner, STRANGER, guild=OTHER_GUILD) == "mods"  # profile_routes decide
    assert _profile(runner, STRANGER, chat_type="dm") is None
    assert _profile(runner, STRANGER, platform=Platform.TELEGRAM) is None
    assert _profile(runner, STRANGER, owner_profile="team_b") == "team_b"


def test_without_the_key_nothing_is_governed(home):
    (home / "config.yaml").write_text(yaml.safe_dump({"gateway": {"multiplex_profiles": True}}), encoding="utf-8")
    runner = _runner()

    assert _profile(runner, STRANGER, roles={EVERYONE}) is None
    assert access_groups.resolve(runner, _inbound(runner, STRANGER)) is access_groups.NOT_GOVERNED
    assert access_groups.restricted_profiles() == frozenset() and access_groups.table_error() is None


def test_without_the_key_a_changed_file_is_not_parsed_on_the_message_path(home, monkeypatch):
    """A file that never names access groups costs no parse per change; one that gets the key is
    read at its next change. A backslash outside double quotes spells no key."""
    from hermes_cli import config_effective
    text = "gateway:\n  multiplex_profiles: true\nterminal:\n  cwd: 'C:\\Users\\me'\nmodel: m{}\n"
    (home / "config.yaml").write_text(text.format(0), encoding="utf-8")
    runner = _runner()
    assert _profile(runner, STRANGER, roles={EVERYONE}) is None
    reads = []
    original = config_effective.load_user_config_effective
    monkeypatch.setattr(config_effective, "load_user_config_effective",
                        lambda path=None, **kw: reads.append(path) or original(path, **kw))

    for step in (1, 2):
        (home / "config.yaml").write_text(text.format(step), encoding="utf-8")
        assert _profile(runner, STRANGER, roles={EVERYONE}) is None
        assert access_groups.restricted_profiles() == frozenset() and access_groups.table_error(runner) is None
    assert reads == []  # a full read would parse once per change
    _write(home, [OPERATORS])
    assert _profile(runner, STRANGER) == "refused" and reads


@pytest.mark.parametrize("text", [
    pytest.param('gateway: {multiplex_profiles: true, "access_groups": %s}\n', id="quoted-key"),
    pytest.param("gateway:\n  multiplex_profiles: true\n  ? access_groups\n  : %s\n", id="explicit-key"),
    pytest.param("anchor: &k access_groups\ngateway:\n  multiplex_profiles: true\n  *k : %s\n", id="alias-key"),
    pytest.param("anchor: &b {access_groups: %s}\ngateway:\n  <<: *b\n  multiplex_profiles: true\n", id="merge-key"),
    pytest.param('gateway: {multiplex_profiles: true, "access\\x5fgroups": %s}\n', id="escaped-key"),
])
def test_a_file_spelling_the_key_any_way_yaml_allows_is_read(home, text):
    import json
    (home / "config.yaml").write_text(yaml.safe_dump({"gateway": {"multiplex_profiles": True}}), encoding="utf-8")
    runner = _runner()
    assert _profile(runner, OWNER) is None

    (home / "config.yaml").write_text(text % json.dumps({"discord": {GUILD: {"groups": [OPERATORS]}}}),
                                      encoding="utf-8")

    assert (_profile(runner, OWNER), _profile(runner, STRANGER)) == ("default", "refused")


@pytest.mark.parametrize("user_file", [True, False], ids=["user-file", "no-user-file"])
def test_a_key_in_the_managed_layer_alone_is_read(home, tmp_path, monkeypatch, user_file):
    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    if user_file:
        (home / "config.yaml").write_text(yaml.safe_dump({"model": {"default": "m"}}), encoding="utf-8")
    runner = _runner()
    runner.config.multiplex_profiles = True
    assert _profile(runner, OWNER) is None

    (managed / "config.yaml").write_text(yaml.safe_dump({"gateway": {"access_groups": {"discord": {
        GUILD: {"groups": [OPERATORS]}}}}}), encoding="utf-8")

    assert (_profile(runner, OWNER), _profile(runner, STRANGER)) == ("default", "refused")


def test_a_user_layer_another_config_backend_serves_is_read(home, monkeypatch):
    """The local file's bytes say nothing about a user layer a non-file backend serves."""
    import copy
    import sys
    import types
    from hermes_cli import config_backend
    served = {"gateway": {"multiplex_profiles": True}}

    class _Plane(config_backend.FileBackend):
        name = "plane"

        def read_user_doc(self, home):
            return copy.deepcopy(served)

    module = types.ModuleType("plugins.config_backends.planetest")
    module.get_backend = lambda backend=_Plane(): backend
    monkeypatch.setitem(sys.modules, "plugins.config_backends.planetest", module)
    monkeypatch.setenv("HERMES_CONFIG_BACKEND", "planetest")
    (home / "config.yaml").write_text("# revision 0\n", encoding="utf-8")
    runner = _runner()
    assert _profile(runner, OWNER) is None

    served["gateway"]["access_groups"] = {"discord": {GUILD: {"groups": [OPERATORS]}}}
    (home / "config.yaml").write_text("# revision 1\n", encoding="utf-8")  # the backend's version changes

    assert (_profile(runner, OWNER), _profile(runner, STRANGER)) == ("default", "refused")


def test_a_worker_config_snapshot_is_the_user_layer(home, monkeypatch):
    """A managed worker's frozen config replaces its file: the restricted profiles come from it."""
    import json
    import os
    from agent import safe_worker_policy
    (home / "config.yaml").write_text(yaml.safe_dump({"gateway": {"multiplex_profiles": True}}), encoding="utf-8")
    snapshot = {"gateway": {"multiplex_profiles": True,
                            "access_groups": {"discord": {GUILD: {"groups": [OPERATORS, MEMBERS]}}}}}
    monkeypatch.setattr(safe_worker_policy, "_policy", safe_worker_policy._SafeWorkerPolicy(
        os.getpid(), False, False, json.dumps(snapshot)))

    assert access_groups.restricted_profiles() == {"members"}


def test_a_file_in_another_encoding_is_left_to_the_loader(home):
    (home / "config.yaml").write_text(yaml.safe_dump({"gateway": {"multiplex_profiles": True}}), encoding="utf-8")
    runner = _runner()
    assert _profile(runner, OWNER) is None

    (home / "config.yaml").write_text(yaml.safe_dump({"gateway": {"multiplex_profiles": True, "access_groups": {
        "discord": {GUILD: {"groups": [OPERATORS]}}}}}), encoding="utf-16")

    assert _profile(runner, OWNER) is None  # nothing was governed, and the loader cannot read it
    assert "cannot be read" in access_groups.table_error(runner)


def test_a_governed_server_stays_refused_when_the_file_breaks_into_text_without_the_key(home):
    _write(home, [OPERATORS])
    runner = _runner()
    assert _profile(runner, OWNER) == "default"

    (home / "config.yaml").write_text("gateway: [unclosed\n", encoding="utf-8")  # a torn write before the section

    assert _profile(runner, OWNER) == "refused"
    assert "cannot be read" in access_groups.table_error(runner)
    assert _profile(runner, OWNER, guild=OTHER_GUILD) is None


@pytest.mark.parametrize("fault", ["no-file", "broken-yaml", "unreadable"])
def test_an_ungoverned_server_resolves_without_the_runner_whatever_the_file_does(home, monkeypatch, fault):
    """Contract rule 2: a server that was never governed is ungoverned on every runner shape, and
    no runner method is asked; only servers governed before refuse while the file is unreadable."""
    from types import SimpleNamespace
    from gateway.session import SessionSource
    _write(home, [OPERATORS])
    strict = MagicMock(spec=GatewayRunner)
    strict.config = load_gateway_config()
    strict._transport_owner.side_effect = AssertionError("the runner was consulted")
    bare = object.__new__(GatewayRunner)
    bare.config = strict.config
    runners = (strict, bare, object.__new__(GatewayRunner), SimpleNamespace(), None)
    governed = SessionSource(platform=Platform.DISCORD, chat_id="7", chat_type="group", scope_id=GUILD, user_id=OWNER)
    assert all(access_groups.resolve(runner, governed).governed for runner in runners[:2])

    def unreadable(_path, **_kw):
        raise PermissionError("config.yaml")

    if fault == "no-file":
        (home / "config.yaml").unlink()
    elif fault == "broken-yaml":
        (home / "config.yaml").write_text("gateway: [unclosed\n", encoding="utf-8")
    else:
        monkeypatch.setattr("hermes_cli.config._load_config_cache_sig", unreadable)

    ungoverned = SessionSource(platform=Platform.DISCORD, chat_id="7", chat_type="group", scope_id=OTHER_GUILD,
                               user_id=OWNER, sender_role_ids=frozenset({OTHER_GUILD}))
    adapter = MagicMock(platform=Platform.DISCORD, _owner_profile=None)
    ungoverned._transport_adapter_ref = weakref.ref(adapter)  # provenance the runner could be asked about
    for runner in runners:
        assert access_groups.resolve(runner, ungoverned, role_ids=frozenset({OTHER_GUILD})) is access_groups.NOT_GOVERNED
        assert access_groups.authorize(runner, ungoverned) is None
        assert access_groups.admits_internal(runner, ungoverned) is True
    assert bare._access_group_intake(adapter, scope_id=OTHER_GUILD, user_id=OWNER, role_ids=[OTHER_GUILD]) is None
    assert access_groups.resolve(strict, governed).refusal == access_groups.INVALID  # governed before: refused


def test_the_file_is_checked_at_most_once_per_interval(home, monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(access_groups, "SIGNATURE_INTERVAL_S", 1.0)
    monkeypatch.setattr(access_groups, "_monotonic", lambda: clock["now"])
    _write(home, [OPERATORS])
    runner = _runner()
    assert _profile(runner, STRANGER) == "refused"
    checks = []
    import hermes_cli.config as config_module
    original = config_module._load_config_cache_sig
    monkeypatch.setattr(config_module, "_load_config_cache_sig", lambda path, **kw: checks.append(path) or original(path, **kw))

    _write(home, [OPERATORS, {"name": "guests", "users": [STRANGER], "profile": "members", "restricted": False}])
    clock["now"] += 0.5
    assert _profile(runner, STRANGER) == "refused" and _profile(runner, OWNER) == "default"
    assert checks == []  # within the interval no file is touched
    clock["now"] += 0.6
    assert _profile(runner, STRANGER) == "members"
    assert checks


def test_a_resolution_error_drops_the_message(home, monkeypatch):
    _write(home, [OPERATORS])
    runner = _runner()

    def broken(_config):
        raise RuntimeError("served set unavailable")

    monkeypatch.setattr("gateway.run._multiplex_profile_homes", broken)

    with pytest.raises(ProfileRouteRejected, match="^error$"):
        access_groups.route(runner, _inbound(runner, OWNER))
    source = _inbound(runner, OWNER)
    source.profile_route_rejected, source.profile = False, None
    assert access_groups.authorize(runner, source) is False  # refused, never raised into the allowlist check
    assert access_groups.admits_internal(runner, source) is False


def test_a_profile_clone_leaves_the_access_groups_behind(tmp_path):
    """``hermes profile create --clone`` copies config.yaml without the multiplexer's settings: a clone
    started on its own would otherwise govern the source's servers with the source's groups."""
    from types import SimpleNamespace

    from hermes_cli.profile_channels import strip_channel_config
    config_path = tmp_path / "config.yaml"
    groups = {"discord": {GUILD: {"groups": [OPERATORS, MEMBERS]}}}
    config_path.write_text(yaml.safe_dump({"model": {"default": "m"}, "gateway": {"access_groups": groups}}),
                           encoding="utf-8")

    strip_channel_config(config_path, SimpleNamespace(platforms=("discord",)))

    assert yaml.safe_load(config_path.read_text(encoding="utf-8")) == {"model": {"default": "m"}}
