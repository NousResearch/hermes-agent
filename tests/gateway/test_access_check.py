"""``gateway.access_check``: a restricted access group runs only in a profile whose config.yaml
passes the baseline rules R1 to R8, judged on what the profile's turns get.

Profiles are real homes with a real config.yaml under a temporary ``HERMES_HOME``. The end-to-end
cases go through a Discord-platform adapter's ``build_source`` and the runner's ``_handle_message``
with the real access-group core and the real check: nothing in between is patched.
"""

import logging
from collections import OrderedDict
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import hermes_yaml as yaml
from gateway import access_check, access_groups
from gateway.access_groups import AccessGroup
from gateway.config import Platform, load_gateway_config
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from tests.gateway.test_access_groups import _Adapter

GUILD = "100000000000000001"
OWNER, MEMBER, MOD = "200000000000000002", "300000000000000003", "400000000000000004"
MOD_ROLE = "600000000000000006"

MEMBERS = AccessGroup(name="members", profile="members", roles=frozenset({GUILD}))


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
    discover_plugins()  # Discord's registry entry: the access-group seam and its required values
    served = [(name, hermes_home if name == "default" else hermes_home / "profiles" / name)
              for name in ("default", "members", "mods")]
    with patch("hermes_cli.profiles.profiles_to_serve", return_value=served):
        yield hermes_home


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(access_check, "_CACHE", OrderedDict())
    monkeypatch.setattr(access_check, "SIGNATURE_INTERVAL_S", 0.0)  # each step sees the file it just wrote
    monkeypatch.setattr(access_groups, "_STATES", OrderedDict(), raising=False)
    monkeypatch.setattr(access_groups, "_SENDERS", OrderedDict(), raising=False)
    monkeypatch.setattr(access_groups, "SIGNATURE_INTERVAL_S", 0.0, raising=False)


def _recipe(profile_home: Path) -> dict:
    """The restricted profile of the documented recipe, its working directory created."""
    (profile_home / "workspace").mkdir(exist_ok=True)
    return {
        "platform_toolsets": {"discord": []},
        "platform_toolsets_exact": ["discord"],
        "context_references": {"enabled": False},
        "gateway": {"strict": True, "trust_recent_files": False, "media_delivery_caches": "none"},
        "discord": {"history_backfill": False},
        "terminal": {"cwd": str(profile_home / "workspace")},
        "memory": {"provider": "", "memory_enabled": False, "user_profile_enabled": False},
        "approvals": {"mode": "manual"},
    }


def _profile(hermes_home: Path, name: str = "members", change=None, *, text: str | None = None) -> Path:
    """Write profile *name*'s config.yaml: the recipe changed by *change*, or *text* as written."""
    profile_home = hermes_home if name == "default" else hermes_home / "profiles" / name
    profile_home.mkdir(parents=True, exist_ok=True)
    config = _recipe(profile_home)
    if change is not None:
        change(config, profile_home)
    (profile_home / "config.yaml").write_text(text if text is not None else yaml.safe_dump(config), encoding="utf-8")
    return profile_home


def _check(profile_home: Path, groups=(MEMBERS,), receiving_bot_profile=False):
    return access_check.check_restricted_profile(profile_home, platform="discord", groups=list(groups),
                                                 receiving_bot_profile=receiving_bot_profile)


def _set(path: str, value):
    def change(config, _home):
        *parents, last = path.split(".")
        node = config
        for part in parents:
            node = node.setdefault(part, {})
        node[last] = value(_home) if callable(value) else value
    return change


def _drop(path: str):
    def change(config, _home):
        *parents, last = path.split(".")
        node = config
        for part in parents:
            node = node[part]
        node.pop(last)
    return change


def test_the_recipe_profile_passes(home):
    assert _check(_profile(home)) == access_check.CheckResult(ok=True)


@pytest.mark.parametrize("change", [
    _set("platform_toolsets.discord", ["web", "terminal", "file"]),  # which toolsets are safe is not judged
    _set("gateway.media_delivery_caches", " OWN "),
    _set("gateway.strict", "yes"),
    _set("gateway.trust_recent_files", "off"),
    _set("discord.history_backfill", "no"),
    _set("approvals.approvers", []),
    _set("approvals.approvers", ["*"]),  # what an unset list means
    _set("approvals.mode", "manual"),
    _set("approvals.unattended_mode", "deny"),
    _set("approvals.cron_mode", "deny"),
    _set("command_allowlist", []),
    _set("security.approval.transport", "builtin"),
    _set("memory.provider", "builtin"),
    _set("terminal.cwd", lambda profile_home: str(profile_home)),
    _set("gateway.media_delivery_allow_dirs", lambda profile_home: [str(profile_home / "workspace" / "out")]),
], ids=["allowed-toolsets", "caches-own", "strict-yes", "trust-off", "backfill-no", "approvers-empty",
        "approvers-star", "approvals-manual", "unattended-deny", "cron-deny", "allowlist-empty",
        "builtin-transport", "builtin-memory", "cwd-home",
        "allow-dir-below-home"])
def test_values_read_as_the_baseline_pass(home, change):
    assert _check(_profile(home, change=change)).ok


@pytest.mark.parametrize("change, rule", [
    (_drop("platform_toolsets_exact"), "R2"),
    (_drop("platform_toolsets.discord"), "R2"),
    (_set("platform_toolsets.discord", ["hermes-discord"]), "R2"),
    (_set("platform_toolsets.discord", ["hermes-cli"]), "R2"),
    (_set("platform_toolsets.discord", ["hermes"]), "R2"),
    (_set("platform_toolsets.discord", ["all"]), "R2"),
    (_set("platform_toolsets.discord", ["*"]), "R2"),
    (_set("platform_toolsets.discord", ["web", "cronjob"]), "R2"),
    (_set("platform_toolsets.discord", ["kanban"]), "R2"),
    (_set("platform_toolsets.discord", ["web", "connections"]), "R2"),
    (_drop("context_references"), "R3"),
    (_set("context_references.enabled", True), "R3"),
    (_drop("gateway.media_delivery_caches"), "R4"),
    (_set("gateway.media_delivery_caches", "all"), "R4"),
    (_set("gateway.media_delivery_caches", "mine"), "R4"),
    (_drop("gateway.strict"), "R4"),
    (_set("gateway.strict", "sometimes"), "R4"),
    (_drop("gateway.trust_recent_files"), "R4"),
    (_set("gateway.trust_recent_files", True), "R4"),
    (_set("gateway.media_delivery_allow_dirs", ["/"]), "R4"),
    (_set("gateway.media_delivery_allow_dirs", lambda profile_home: str(profile_home)), "R4"),
    (_set("gateway.media_delivery_allow_dirs", lambda profile_home: [str(profile_home / "out"), "/srv"]), "R4"),
    (_drop("discord.history_backfill"), "R5"),
    (_set("discord.history_backfill", "true"), "R5"),
    (_drop("terminal.cwd"), "R6"),
    (_set("terminal.cwd", "."), "R6"),
    (_set("terminal.cwd", "workspace"), "R6"),
    (_set("terminal.cwd", lambda profile_home: str(profile_home.parent)), "R6"),
    (_set("terminal.cwd", lambda profile_home: str(profile_home / ".." / "mods")), "R6"),
    (_set("terminal.cwd", lambda profile_home: str(profile_home / "nowhere")), "R6"),
    (_set("memory.provider", "kb_memory"), "R7"),
    (_set("memory", "kb_memory"), "R7"),
    (_set("memory.provider", "../elsewhere"), "R7"),
    (_set("approvals.approvers", ["700000000000000007"]), "R8"),
    (_set("approvals.mode", "off"), "R8"),
    (_set("approvals.mode", False), "R8"),
    (_set("approvals.unattended_mode", "approve"), "R8"),
    (_set("approvals.mode", "smart"), "R8"),
    (_drop("approvals.mode"), "R8"),
    (_set("approvals.cron_mode", "approve"), "R8"),
    (_set("approvals.single_query_mode", "allow"), "R8"),
    (_set("command_allowlist", ["*"]), "R8"),
    (_set("command_allowlist", ["recursive delete"]), "R8"),
    (_set("security.approval.transport", "approval_relay"), "R8"),
    (_set("platform_toolsets.discord", ["discord"]), "R2"),
    (_set("platform_toolsets.discord", ["web", "discord_admin"]), "R2"),
], ids=["not-exact", "no-saved-list", "hermes-discord", "hermes-cli", "legacy-hermes", "all", "star",
        "cronjob", "kanban", "connections", "references-default", "references-on", "caches-unset", "caches-all",
        "caches-unknown", "strict-unset", "strict-unknown", "trust-unset", "trust-on", "allow-root",
        "allow-home-itself", "allow-one-outside", "backfill-unset",
        "backfill-true", "cwd-unset", "cwd-placeholder", "cwd-relative", "cwd-outside", "cwd-dotdot",
        "cwd-missing",
        "provider-without-fields", "memory-not-mapping", "provider-unsafe-name", "approver-listed",
        "approvals-off", "approvals-off-yaml-bool", "unattended-approve", "approvals-smart", "approvals-mode-unset",
        "cron-approve", "single-query-approve", "allowlist-star", "allowlist-pattern-key", "plugin-transport",
        "discord-tool", "discord-admin-tool"])
def test_a_profile_breaking_one_rule_fails_that_rule_alone(home, change, rule):
    result = _check(_profile(home, change=change))
    assert (result.ok, result.waivable) == (False, True)
    assert result.findings and all(line.startswith(f"{rule} ") for line in result.findings), result.findings


def test_composite_toolsets_are_judged_by_the_tools_they_grant(home):
    """``hermes-discord`` names neither ``cronjob`` nor Discord's tools, yet resolves to them."""
    result = _check(_profile(home, change=_set("platform_toolsets.discord", ["hermes-discord"])))
    assert result.findings == ("R2 platform_toolsets.discord: grants the cronjob tools",
                               "R2 platform_toolsets.discord: grants the connections tools",
                               "R2 platform_toolsets.discord: grants discord, discord_admin, which the platform forbids restricted profiles")


def test_disabled_toolsets_take_their_tools_off_the_list(home):
    """``all`` is judged by what the agent gets: everything but what ``agent.disabled_toolsets`` takes
    off after expansion."""
    def change(config, profile_home):
        _set("platform_toolsets.discord", ["all"])(config, profile_home)
        _set("agent.disabled_toolsets", ["cronjob", "kanban", "connections", "discord", "discord_admin"])(config, profile_home)
    assert _check(_profile(home, change=change)).ok
    assert _check(_profile(home, change=_set("platform_toolsets.discord", ["all"]))).findings == (
        "R2 platform_toolsets.discord: grants the cronjob tools", "R2 platform_toolsets.discord: grants the kanban tools",
        "R2 platform_toolsets.discord: grants the connections tools",
        "R2 platform_toolsets.discord: grants discord, discord_admin, which the platform forbids restricted profiles")


@pytest.mark.parametrize("delegation, finding", [
    ({"profile": "default"}, "R2 delegation.profile: delegate_task runs subagents as the profile it names"),
    ({"profile": "${OPS_PROFILE}"}, "R2 delegation.profile: delegate_task runs subagents as the profile it names"),
    ({"backend": "profile_routes", "backends": {"profile_routes": {"profiles": [{"name": "default"}]}}},
     "R2 delegation.backend: is not default, and another backend may run subagents as another profile"),
    ({"backend": "${DELEGATION_BACKEND}"},
     "R2 delegation.backend: is not default, and another backend may run subagents as another profile"),
], ids=["profile", "profile-reference", "profile-routes-backend", "backend-reference"])
def test_delegation_that_can_run_subagents_as_another_profile_fails_r2_with_delegate_task(
        home, monkeypatch, delegation, finding):
    """A profile route runs the child in that profile's home, secret scope and terminal policy. The
    default backend's route is the ``delegation`` section; another backend picks routes of its own. A
    reference counts as set, whatever it expands to here."""
    monkeypatch.setenv("OPS_PROFILE", "")
    monkeypatch.setenv("DELEGATION_BACKEND", "default")
    granted = _set("platform_toolsets.discord", ["terminal", "delegation"])
    profile_home = _profile(home, change=lambda c, h: (granted(c, h), _set("delegation", delegation)(c, h)))
    assert _check(profile_home).findings == (finding,)
    assert _check(_profile(home, change=_set("delegation", delegation))).ok  # no delegate_task: not read
    default_route = {"backend": " Default ", "profile": "", "model": "some-model"}
    assert _check(_profile(home, change=lambda c, h: (granted(c, h), _set("delegation", default_route)(c, h)))).ok


def test_a_required_value_counts_where_the_platform_loader_reads_it(home):
    """A nested ``platforms.discord.extra`` value wins over the root block for the backfill switch; the
    check reads the same winner."""
    from gateway.run_config_loaders import _profile_history_backfill
    profile_home = _profile(home, change=_set("platforms", {"discord": {"extra": {"history_backfill": True}}}))
    assert _profile_history_backfill(profile_home, Platform.DISCORD) is None  # the switch backfills
    assert _check(profile_home).findings == ('R5 discord.history_backfill: must be false',)


def test_a_working_directory_in_a_git_repository_rooted_outside_the_home_fails(home, tmp_path):
    """Project context files (AGENTS.md) are collected from the git root down to the directory."""
    profile_home = _profile(home)
    assert _check(profile_home).ok and _check(profile_home).ok  # the second look is a kept result
    (tmp_path / ".git").mkdir()
    assert _check(profile_home).findings == (
        "R6 terminal.cwd: lies in a git repository whose root is outside the profile's home",)
    (profile_home / "workspace" / ".git").mkdir()  # a repository of its own, inside the home
    assert _check(profile_home).ok


def test_a_working_directory_swapped_for_a_symlink_is_seen_without_a_config_change(home, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    profile_home = _profile(home)
    assert _check(profile_home).ok and _check(profile_home).ok  # the second look is a kept result
    (profile_home / "workspace").rmdir()
    (profile_home / "workspace").symlink_to(outside)
    assert _check(profile_home).findings == ("R6 terminal.cwd: is not an absolute path inside the profile's home",)


def test_a_working_directory_that_does_not_exist_fails(home):
    """The turn would work in, and read project context files from, the gateway process's own working
    directory. Whether it exists is looked at again without a config change."""
    profile_home = _profile(home)
    assert _check(profile_home).ok and _check(profile_home).ok  # the second look is a kept result
    (profile_home / "workspace").rmdir()
    assert _check(profile_home).findings == ("R6 terminal.cwd: is not an existing directory",)
    (profile_home / "workspace").mkdir()
    assert _check(profile_home).ok


def test_toolsets_are_resolved_as_the_profile_sees_them(home):
    """A platform bundle that left core resolves to the core tools only where its plugin registered
    its toolsets: here for the members profile alone, which is where the turn runs."""
    from hermes_cli.left_core_migration.rows import legacy_bundle_toolsets
    from hermes_constants import hermes_home_key
    from tools.registry import registry
    profile_home = _profile(home, change=_set("platform_toolsets.discord", ["hermes-feishu"]))
    scope = hermes_home_key(profile_home)
    parts = legacy_bundle_toolsets("hermes-feishu")
    assert parts
    for part in parts:
        registry.register(name=f"probe_{part}", toolset=part, handler=lambda **kw: "", scope=scope,
                          schema={"name": f"probe_{part}", "description": "probe",
                                  "parameters": {"type": "object", "properties": {}}})
    try:
        assert _check(profile_home).findings == ("R2 platform_toolsets.discord: grants the cronjob tools",
                                                 "R2 platform_toolsets.discord: grants the kanban tools",
                                                 "R2 platform_toolsets.discord: grants the connections tools")
    finally:
        for part in parts:
            registry.deregister(f"probe_{part}", scope=scope)


def test_a_symlink_out_of_the_home_is_outside(home, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    profile_home = _profile(home)
    (profile_home / "link").symlink_to(outside)
    profile_home = _profile(home, change=_set("terminal.cwd", lambda h: str(h / "link")))
    assert [line.split(":")[0] for line in _check(profile_home).findings] == ["R6 terminal.cwd"]


def test_a_platform_without_declarations_fails_r2_and_r5(home):
    findings = access_check.check_restricted_profile(_profile(home), platform="nosuchplatform", groups=[MEMBERS],
                                                     receiving_bot_profile=False).findings
    assert "R2 nosuchplatform: the platform declares no tools a restricted profile must not have" in findings
    assert "R5 nosuchplatform: the platform declares no values a restricted profile must hold" in findings


def test_the_live_registry_entry_decides_the_required_values(home, monkeypatch):
    from types import SimpleNamespace
    from gateway.platform_registry import platform_registry
    required = {"discord.history_backfill": False, "discord.require_mention": True}
    monkeypatch.setattr(platform_registry, "get", lambda name: SimpleNamespace(restricted_profile_values=required))
    assert _check(_profile(home)).findings == ("R5 discord.require_mention: must be true",)


def test_the_live_registry_entry_decides_the_forbidden_tools(home, monkeypatch):
    from types import SimpleNamespace
    from gateway.platform_registry import platform_registry
    monkeypatch.setattr(platform_registry, "get", lambda name: SimpleNamespace(restricted_forbidden_tools=("web_search",)))
    assert _check(_profile(home, change=_set("platform_toolsets.discord", ["web"]))).findings == (
        "R2 platform_toolsets.discord: grants web_search, which the platform forbids restricted profiles",)


def test_the_receiving_bots_own_profile_fails_r5(home):
    """Its adapter reads the backfill switch from its own environment before config.yaml."""
    profile_home = _profile(home)
    assert _check(profile_home).ok
    result = _check(profile_home, receiving_bot_profile=True)
    assert (result.findings, result.waivable) == ((
        "R5 discord: a restricted group cannot run in the receiving bot's own profile; the adapter reads its own "
        "environment first",), True)


def test_a_process_running_with_approvals_bypassed_fails_r8(home, monkeypatch):
    from approval import gate
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", True)
    assert _check(_profile(home)).findings == ("R8 approvals: this process bypasses approvals (--yolo)",)


def test_a_reference_in_the_managed_layer_fails(home, monkeypatch):
    from hermes_cli import managed_scope
    profile_home = _profile(home)
    monkeypatch.setattr(managed_scope, "load_managed_config", lambda *a, **kw: {"approvals": {"approvers": ["${X}"]}})
    assert "R8 approvals.approvers: written as a ${...} reference, which the check does not follow" in \
        _check(profile_home).findings


@pytest.mark.parametrize("text, finding", [
    (None, "R1 config.yaml: missing"),
    ("platform_toolsets: {discord: [web\n", "R1 config.yaml: does not parse to a mapping"),
    ("- a list\n", "R1 config.yaml: does not parse to a mapping"),
], ids=["missing", "broken", "list-root"])
def test_a_config_that_cannot_be_read_fails_r1(home, text, finding):
    profile_home = _profile(home)
    if text is None:
        (profile_home / "config.yaml").unlink()
    else:
        (profile_home / "config.yaml").write_text(text, encoding="utf-8")
    assert _check(profile_home) == access_check.CheckResult(ok=False, findings=(finding,))


@pytest.mark.parametrize("change, finding", [
    (_set("terminal.cwd", "${MEMBERS_CWD}"),
     "R6 terminal.cwd: written as a ${...} reference, which the check does not follow"),
    (_set("platform_toolsets.discord", ["${MEMBERS_TOOLS}"]),
     "R2 platform_toolsets.discord: written as a ${...} reference, which the check does not follow"),
    (lambda c, h: (_drop("discord")(c, h), _set("gateway.discord.history_backfill", "${MEMBERS_BACKFILL}")(c, h)),
     "R5 gateway.discord.history_backfill: written as a ${...} reference, which the check does not follow"),
], ids=["cwd", "toolsets", "gateway-platform-block"])
def test_a_checked_value_written_as_a_reference_fails(home, monkeypatch, change, finding):
    """The turn expands it in the serving profile's scope (the terminal not at all), the check where it
    is asked: whatever it expands to here proves nothing."""
    profile_home = _profile(home, change=change)
    monkeypatch.setenv("MEMBERS_CWD", str(profile_home / "workspace"))
    monkeypatch.setenv("MEMBERS_TOOLS", "web")
    monkeypatch.setenv("MEMBERS_BACKFILL", "false")
    assert _check(profile_home).findings == (finding,)


def test_findings_name_no_configured_value(home):
    secret = "/srv/very-private-path"
    result = _check(_profile(home, change=lambda c, h: (_set("terminal.cwd", secret)(c, h),
                                                        _set("approvals.approvers", ["777777777777777777"])(c, h))))
    assert [line.split(":")[0] for line in result.findings] == ["R6 terminal.cwd", "R8 approvals.approvers"]
    assert not any(secret in line or "777777777777777777" in line for line in result.findings)


def test_a_rule_that_cannot_judge_makes_the_result_unwaivable_and_is_asked_again(home, monkeypatch):
    """Kept for the interval like a verdict (no parse per resolution), judged again after it although
    the file did not change."""
    from tools import toolsets
    clock = [100.0]
    monkeypatch.setattr(access_check, "SIGNATURE_INTERVAL_S", 1.0)
    monkeypatch.setattr(access_check, "_monotonic", lambda: clock[0])
    profile_home = _profile(home)

    def broken(config, platform, **kw):
        raise RuntimeError("registry unavailable")

    original = toolsets._get_platform_tools
    monkeypatch.setattr(toolsets, "_get_platform_tools", broken)
    result = _check(profile_home)
    assert (result.ok, result.waivable) == (False, False)
    assert result.findings == ("R2 check: the rule could not be judged (RuntimeError)",)
    monkeypatch.setattr(toolsets, "_get_platform_tools", original)
    clock[0] += 0.5
    assert _check(profile_home) == result
    clock[0] += 0.6
    assert _check(profile_home).ok


def test_the_check_never_raises(home):
    result = access_check.check_restricted_profile(None, platform="discord", groups=[MEMBERS],
                                                   receiving_bot_profile=False)
    assert (result.ok, result.waivable) == (False, False)


def test_a_warm_check_reads_no_file_and_an_edit_on_the_host_is_seen_by_the_next_call(home, monkeypatch):
    profile_home = _profile(home)
    # The first look loads the profile's plugins to resolve its toolsets; the tool registry they
    # change is judged once more.
    assert _check(profile_home).ok and _check(profile_home).ok
    reads = []
    real = access_check.load_user_config_effective
    monkeypatch.setattr(access_check, "load_user_config_effective",
                        lambda *a, **kw: reads.append(a) or real(*a, **kw))
    assert _check(profile_home).ok and _check(profile_home).ok
    assert reads == []
    _profile(home, change=_set("platform_toolsets.discord", ["web", "terminal", "cronjob"]))
    assert _check(profile_home).findings == ("R2 platform_toolsets.discord: grants the cronjob tools",)
    assert len(reads) == 1


def test_the_signature_is_taken_at_most_once_per_interval(home, monkeypatch):
    """Several resolutions of one message take no file system call; the next look after the interval
    sees an edit."""
    from hermes_cli import config as config_module
    clock = [100.0]
    monkeypatch.setattr(access_check, "SIGNATURE_INTERVAL_S", 1.0)
    monkeypatch.setattr(access_check, "_monotonic", lambda: clock[0])
    profile_home = _profile(home)
    assert _check(profile_home).ok
    signatures = []
    real = config_module._load_config_cache_sig
    monkeypatch.setattr(config_module, "_load_config_cache_sig", lambda *a, **kw: signatures.append(a) or real(*a, **kw))
    _profile(home, change=_set("gateway.strict", False))
    clock[0] += 0.5
    assert _check(profile_home).ok and signatures == []
    clock[0] += 0.6
    assert _check(profile_home).findings == ("R4 gateway.strict: is not on",)


# --- R7: the memory provider's fields (the plugin field registry) ------------------------------------


@pytest.fixture
def kb_fields(home):
    """A provider ``kb_memory`` that registered its access-group fields from the members home."""
    from hermes_cli import access_fields
    from hermes_constants import hermes_home_key
    holder = hermes_home_key(home / "profiles" / "members")
    access_fields.register("kb_memory", {"credentials": {"type": "env_name"}, "write_scope": {"type": "str"}},
                           holder=holder)
    yield
    access_fields.unregister("kb_memory", holder=holder)


def _with_provider(config, _home):
    config["memory"]["provider"] = "kb_memory"


def _group(name, fields=None):
    return AccessGroup(name=name, profile="members", roles=frozenset({GUILD}), fields=fields or {})


def test_a_provider_with_valid_fields_for_every_judged_group_passes(home, kb_fields):
    fields = {"kb_memory": {"credentials": "KB_KEY_MEMBERS"}}
    assert _check(_profile(home, change=_with_provider), groups=[_group("members", fields)]).ok


@pytest.mark.parametrize("fields, finding", [
    (None, "R7 members fields.kb_memory: not set"),
    ({"kb_memory": {"credentials": "not a name"}}, "R7 members fields.kb_memory.credentials: expected the "
                                                  "name of a .env variable (A-Z, 0-9, _; up to 64 characters)"),
    ({"kb_memory": {"nope": "x"}}, "R7 members fields.kb_memory.nope: not a registered field"),
], ids=["unset", "invalid", "unknown-field"])
def test_a_group_without_valid_fields_for_the_provider_fails_r7(home, kb_fields, fields, finding):
    result = _check(_profile(home, change=_with_provider), groups=[_group("members", fields)])
    assert result.findings == (finding,) and result.waivable


def test_r7_judges_only_the_groups_it_is_given(home, kb_fields):
    valid = _group("members", {"kb_memory": {"write_scope": "srv-members"}})
    profile_home = _profile(home, change=_with_provider)
    assert _check(profile_home, groups=[valid]).ok
    assert _check(profile_home, groups=[valid, _group("newcomers")]).findings == (
        "R7 newcomers fields.kb_memory: not set",)


def test_fields_registered_from_another_profile_do_not_count(home):
    from hermes_cli import access_fields
    from hermes_constants import hermes_home_key
    other = hermes_home_key(home / "profiles" / "mods")
    access_fields.register("kb_memory", {"credentials": {"type": "env_name"}}, holder=other)
    try:
        group = _group("members", {"kb_memory": {"credentials": "KB_KEY_MEMBERS"}})
        assert _check(_profile(home, change=_with_provider), groups=[group]).findings == (
            "R7 memory.provider: the provider registered no access group fields in this profile",)
    finally:
        access_fields.unregister("kb_memory", holder=other)


# --- end to end: the real core with the real check --------------------------------------------------


def _write_server(hermes_home: Path, *, enforce_checks: bool = True, governed: bool = True, extra=(),
                  recipe: bool = False):
    """The default profile's config.yaml with one governed server (*extra* groups listed before
    ``members``); *recipe*: the default profile itself is configured like a restricted one."""
    groups = [{"name": "operators", "users": [OWNER], "profile": "default", "restricted": False, "admin": True},
              {"name": "moderators", "roles": [MOD_ROLE], "profile": "mods"}, *extra,
              {"name": "members", "roles": [GUILD], "profile": "members"}]
    config = _recipe(hermes_home) if recipe else {}
    gateway = {**config.get("gateway", {}), "multiplex_profiles": True}
    if governed:
        gateway["access_groups"] = {"discord": {GUILD: {"enforce_checks": enforce_checks, "groups": groups}}}
    (hermes_home / "config.yaml").write_text(yaml.safe_dump({**config, "gateway": gateway}), encoding="utf-8")


def _runner():
    runner = MagicMock(spec=GatewayRunner)
    runner.config = load_gateway_config()
    for name in ("_profile_name_for_source", "_hm_admit_event", "_canonicalize", "_resolve_profile_home_for_source"):
        setattr(runner, name, getattr(GatewayRunner, name).__get__(runner))
    runner._transport_owner = lambda _source: None
    runner._owning_profile = lambda _adapter, _platform: (True, None)
    runner._primary_profile_name = "default"
    runner._startup_restore_in_progress = False
    runner._hm_pre_gateway_dispatch_hook = AsyncMock(return_value=None)
    return runner


def _inbound(runner, user_id, roles):
    adapter = _Adapter.__new__(_Adapter)
    adapter.platform, adapter.gateway_runner = Platform.DISCORD, runner
    adapter.set_owner_profile(None)
    return adapter.build_source(chat_id="700000000000000007", chat_type="group", user_id=user_id, guild_id=GUILD,
                                sender_role_ids=frozenset(roles))


def _runs_in(runner, user_id, roles=()):
    source = _inbound(runner, user_id, roles)
    return "refused" if source.profile_route_rejected else source.profile


async def _dropped(runner, source) -> bool:
    runner._hm_pre_gateway_dispatch_hook.reset_mock()
    result = await GatewayRunner._handle_message(runner, MessageEvent(text="hi", source=source))
    return result is None and not runner._hm_pre_gateway_dispatch_hook.await_count


@pytest.mark.asyncio
async def test_a_failing_profile_withdraws_its_group_and_the_other_groups_run(home):
    _write_server(home)
    _profile(home, "members", _set("platform_toolsets.discord", ["hermes-discord"]))
    _profile(home, "mods")
    runner = _runner()
    assert _runs_in(runner, MEMBER, [GUILD]) == "refused"
    assert await _dropped(runner, _inbound(runner, MEMBER, [GUILD]))
    assert _runs_in(runner, MOD, [GUILD, MOD_ROLE]) == "mods"
    assert _runs_in(runner, OWNER, [GUILD]) == "default"


@pytest.mark.asyncio
async def test_a_profile_changed_on_the_host_decides_the_next_message(home):
    _write_server(home)
    _profile(home, "mods")
    _profile(home, "members")
    runner = _runner()
    assert _runs_in(runner, MEMBER, [GUILD]) == "members"
    _profile(home, "members", _set("gateway.strict", False))  # widened on the host, no restart
    assert _runs_in(runner, MEMBER, [GUILD]) == "refused"
    assert await _dropped(runner, _inbound(runner, MEMBER, [GUILD]))
    _profile(home, "members")
    assert _runs_in(runner, MEMBER, [GUILD]) == "members"


@pytest.mark.parametrize("change", [
    _set("platform_toolsets.discord", ["discord"]),
    _set("approvals.mode", "off"),
], ids=["discord-tool", "approvals-off"])
def test_a_member_profile_with_a_discord_tool_or_approvals_off_is_refused(home, change):
    _write_server(home)
    _profile(home, "mods")
    _profile(home, "members", change)
    runner = _runner()
    assert _runs_in(runner, MEMBER, [GUILD]) == "refused"
    assert _runs_in(runner, MOD, [GUILD, MOD_ROLE]) == "mods"


def test_a_restricted_group_in_the_receiving_bots_own_profile_is_refused(home, caplog):
    """The bot's adapter reads its own environment before config.yaml; enforce_checks: false waives it."""
    regular = "800000000000000008"
    regulars = {"name": "regulars", "users": [regular], "profile": "default"}
    _write_server(home, extra=[regulars], recipe=True)
    _profile(home, "mods")
    runner = _runner()
    assert _runs_in(runner, regular, [GUILD]) == "refused"
    assert _runs_in(runner, OWNER, [GUILD]) == "default"  # unrestricted: no check
    assert _runs_in(runner, MOD, [GUILD, MOD_ROLE]) == "mods"
    _write_server(home, enforce_checks=False, extra=[regulars], recipe=True)
    with caplog.at_level(logging.WARNING, logger="gateway.access_groups"):
        assert _runs_in(_runner(), regular, [GUILD]) == "default"
    assert any("R5 discord: a restricted group cannot run in the receiving bot's own profile" in r.getMessage()
               for r in caplog.records)


def test_enforce_checks_false_runs_a_failing_profile_with_a_warning(home, caplog):
    _write_server(home, enforce_checks=False)
    _profile(home, "mods")
    _profile(home, "members", _set("context_references.enabled", True))
    runner = _runner()
    with caplog.at_level(logging.WARNING, logger="gateway.access_groups"):
        assert _runs_in(runner, MEMBER, [GUILD]) == "members"
    assert any("fails the baseline check (R3 context_references.enabled" in r.getMessage() for r in caplog.records)


def test_without_access_groups_no_profile_is_checked(home, monkeypatch):
    _write_server(home, governed=False)
    _profile(home, "members", _set("platform_toolsets.discord", ["all"]))
    calls = []
    real = access_check.check_restricted_profile
    monkeypatch.setattr(access_check, "check_restricted_profile", lambda *a, **kw: calls.append(a) or real(*a, **kw))
    runner = _runner()
    assert _runs_in(runner, MEMBER, [GUILD]) is None  # today's path: the bot's profile
    assert calls == []
