"""``hermes_cli.left_core_migration``: homes that used a feature that left core get its catalog plugin.

Real config/.env files under a temp home; the catalog lookup and the network install are stand-ins
(the live install is exercised end to end outside the unit suite).
"""

from __future__ import annotations

from pathlib import Path

import pytest

import hermes_cli.left_core_migration as lcm
from hermes_cli.left_core_migration import homes as lcm_homes
from hermes_cli.left_core_migration import migrate as lcm_migrate
from hermes_cli.left_core_migration import notices as lcm_notices


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(lcm_migrate, "_attempted", set())
    monkeypatch.delenv("HASS_TOKEN", raising=False)
    # A catalog that lists every left-core plugin; never the network.
    import hermes_cli.memory_provider_migration as mpm
    monkeypatch.setattr(mpm, "catalog_source", lambda name: name)


def _home(tmp_path: Path, name: str = "home", *, env: str = "", config: str = "") -> Path:
    home = tmp_path / name
    home.mkdir(parents=True)
    if env:
        (home / ".env").write_text(env, encoding="utf-8")
    if config:
        (home / "config.yaml").write_text(config, encoding="utf-8")
    return home


# The uncommented platform_toolsets block cli-config.yaml.example carried (the homeassistant row from
# 1aa7badb3c until fb9fc8a3dd). The installers (install.sh, install.ps1, the Docker hook) and
# `hermes doctor` seed config.yaml from that file, so the block alone says nothing about use.
_EXAMPLE_PLATFORM_TOOLSETS = (
    "platform_toolsets:\n"
    "  cli: [hermes-cli]\n"
    "  telegram: [hermes-telegram]\n"
    "  discord: [hermes-discord]\n"
    "  whatsapp: [hermes-whatsapp]\n"
    "  slack: [hermes-slack]\n"
    "  signal: [hermes-signal]\n"
    "  homeassistant: [hermes-homeassistant]\n"
    "  qqbot: [hermes-qqbot]\n"
    "  yuanbao: [hermes-yuanbao]\n"
    "  teams: [hermes-teams]\n"
    "  google_chat: [hermes-google_chat]\n"
)


@pytest.mark.parametrize(("env", "config"), [
    ("HASS_TOKEN=abc\n", ""),
    ("", "platforms:\n  homeassistant:\n    enabled: true\n"),
    ("", "gateway:\n  platforms:\n    homeassistant:\n      enabled: true\n"),
    ("", "platforms:\n  homeassistant:\n    token: inline-token\n"),
    ("", "platform_toolsets:\n  cli: [hermes-cli, homeassistant]\n"),
    ("", "toolsets: [hermes-cli, homeassistant]\n"),
    # The Home Assistant row counts once the platform itself is on.
    ("", "platforms:\n  homeassistant:\n    enabled: true\n"
         "platform_toolsets:\n  homeassistant: [hermes-homeassistant]\n"),
])
def test_homeassistant_in_use_matches_what_core_activated(tmp_path, env, config):
    assert lcm.homeassistant_in_use(_home(tmp_path, env=env, config=config)) is True


@pytest.mark.parametrize(("env", "config"), [
    ("", ""),
    ("HASS_TOKEN=\n", ""),
    ("", "platforms:\n  homeassistant:\n    enabled: false\n    token: t\n"),
    ("", "platform_toolsets:\n  cli: [hermes-cli]\n"),
    ("OPENAI_API_KEY=sk\n", "platforms:\n  telegram:\n    enabled: true\n"),
    # The platform's own row only scoped Home Assistant's own sessions, which need the platform on.
    ("", "platform_toolsets:\n  homeassistant: [hermes-homeassistant]\n"),
    ("", _EXAMPLE_PLATFORM_TOOLSETS),
])
def test_homeassistant_not_in_use(tmp_path, env, config):
    assert lcm.homeassistant_in_use(_home(tmp_path, env=env, config=config)) is False


_JSON_ON = '{"platforms": {"homeassistant": {"enabled": true, "token": "t"}}}'


def test_a_malformed_platform_extra_falls_back_to_gateway_json_like_the_loader(tmp_path):
    """Another platform's non-mapping ``extra`` makes the gateway drop config.yaml for gateway.json;
    the migration reads the same layers instead of raising out of the home's whole migration."""
    home = _home(tmp_path, config="platforms:\n  homeassistant:\n    enabled: false\n"
                                    "  discord:\n    extra: null\n")
    (home / "gateway.json").write_text(_JSON_ON, encoding="utf-8")
    assert lcm.homeassistant_in_use(home) is True


@pytest.mark.parametrize(("gateway_json", "config", "in_use"), [
    (_JSON_ON, "", True),
    ("", "gateway:\n  homeassistant:\n    enabled: true\n    token: t\n", True),
    ("", "gateway:\n  platforms:\n    homeassistant:\n      enabled: true\n      token: t\n"
         "platforms:\n  homeassistant:\n    extra:\n      url: http://ha.local\n", True),
    (_JSON_ON, "platforms:\n  homeassistant:\n    enabled: false\n", False),
])
def test_in_use_reads_the_platform_config_the_gateway_loader_merged(tmp_path, gateway_json, config, in_use):
    """legacy gateway.json, gateway.<platform> shorthand and nested+top-level blocks enabled core's
    adapter; the last explicit ``enabled`` (here config.yaml over gateway.json) still wins."""
    home = _home(tmp_path, config=config)
    if gateway_json:
        (home / "gateway.json").write_text(gateway_json, encoding="utf-8")
    assert lcm.homeassistant_in_use(home) is in_use


def test_process_env_token_counts_only_for_the_active_home(tmp_path, monkeypatch):
    home = _home(tmp_path)
    monkeypatch.setenv("HASS_TOKEN", "from-systemd")
    assert lcm.homeassistant_in_use(home) is False
    assert lcm.homeassistant_in_use(home, process_env=True) is True


def test_migrate_home_installs_the_catalog_plugin_once(tmp_path):
    home = _home(tmp_path, env="HASS_TOKEN=abc\n")
    calls, said = [], []

    def install(name):
        calls.append(name)
        (home / "plugins" / name).mkdir(parents=True)
        return {"ok": True}

    assert lcm.migrate_home(home, install=install, say=said.append) == ["homeassistant"]
    assert calls == ["homeassistant"]
    assert "✓ Home Assistant moved out of core" in said[0]
    # Installed now: a second pass is a no-op and silent.
    said.clear()
    assert lcm.migrate_home(home, install=install, say=said.append) == []
    assert calls == ["homeassistant"] and said == []


def test_migration_keeps_a_toolset_off_where_core_had_it_off(tmp_path):
    """Core's homeassistant toolset was on only where a platform's saved list (or default composite)
    carried it; as a plugin toolset it is on everywhere not in known_plugin_toolsets."""
    from tools.toolsets import _enabled_plugin_toolsets
    home = _home(tmp_path, env="HASS_TOKEN=abc\n", config=(
        "platform_toolsets:\n  telegram: [web, terminal, file]\n  discord: [hermes-discord]\n"
        "  slack: [web, homeassistant]\n"))
    lcm.migrate_home(home, install=lambda n: {"ok": True}, say=lambda m: None)
    config = lcm_homes._read_config(home)
    enabled = {p: bool(_enabled_plugin_toolsets(config, p, sel, {"homeassistant"})) for p, sel in {
        "telegram": ["web", "terminal", "file"], "discord": ["hermes-discord"], "slack": ["web", "homeassistant"],
        "cli": ["hermes-cli"], "webhook": ["hermes-webhook"], "acp": ["hermes-acp"]}.items()}
    assert enabled == {"telegram": False, "discord": True, "slack": True, "cli": True,
                       "webhook": False, "acp": False}


def test_migrate_home_reports_a_failed_install_with_the_command(tmp_path):
    home = _home(tmp_path, env="HASS_TOKEN=abc\n")
    said = []
    assert lcm.migrate_home(home, install=lambda n: {"ok": False, "error": "network down"}, say=said.append) == []
    assert "could not be installed automatically: network down" in said[0]
    assert "plugins install homeassistant" in said[0]


def test_home_without_homeassistant_gets_nothing_and_no_notice(tmp_path):
    home = _home(tmp_path, env="OPENAI_API_KEY=sk\n")
    said = []
    assert lcm.migrate_home(home, install=lambda n: pytest.fail("installed"), say=said.append) == []
    assert said == []


def test_a_disabled_or_present_plugin_is_left_alone(tmp_path):
    home = _home(tmp_path, env="HASS_TOKEN=abc\n")
    (home / "plugins" / "homeassistant").mkdir(parents=True)
    assert lcm.migrate_home(home, install=lambda n: pytest.fail("reinstalled"), say=print) == []


def test_a_preinstalled_plugin_gets_the_scope_conversion_once(tmp_path):
    """A plugin installed before the update (inert while core shipped HA) is not proof the core-era
    toolset scope was converted; the conversion runs once and never undoes a later user choice."""
    from hermes_cli.config import read_user_config_raw, save_config
    from hermes_cli.tools_config import _save_platform_tools
    from tools.toolsets import _enabled_plugin_toolsets
    home = _home(tmp_path, env="HASS_TOKEN=abc\n", config="platform_toolsets:\n  telegram: [web]\n")
    (home / "plugins" / "homeassistant").mkdir(parents=True)
    selections = {"telegram": ["web"], "acp": ["hermes-acp"], "webhook": ["hermes-webhook"]}

    def ha_on() -> dict:
        config = lcm_homes._read_config(home)
        selections["telegram"] = config["platform_toolsets"]["telegram"]
        return {p: bool(_enabled_plugin_toolsets(config, p, sel, {"homeassistant"})) for p, sel in selections.items()}

    lcm.migrate_home(home, install=lambda n: pytest.fail("reinstalled"), say=print)
    assert ha_on() == {"telegram": False, "acp": False, "webhook": False}

    config = read_user_config_raw(home / "config.yaml")
    _save_platform_tools(config, "telegram", {"web", "homeassistant"})  # the user's later choice
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    token = set_hermes_home_override(home)
    try:
        save_config(config)
    finally:
        reset_hermes_home_override(token)
    lcm.migrate_home(home, install=lambda n: pytest.fail("reinstalled"), say=print)
    assert ha_on() == {"telegram": True, "acp": False, "webhook": False}


def test_catalog_miss_is_reported_not_installed(tmp_path, monkeypatch):
    import hermes_cli.memory_provider_migration as mpm
    monkeypatch.setattr(mpm, "catalog_source", lambda name: None)
    home = _home(tmp_path, env="HASS_TOKEN=abc\n")
    said = []
    assert lcm.migrate_home(home, install=lambda n: pytest.fail("installed"), say=said.append) == []
    assert "cannot find in the plugin catalog" in said[0]


def test_migrate_all_homes_migrates_only_the_profile_that_used_it(tmp_path, monkeypatch):
    import pm.plugins_state as ps
    a = _home(tmp_path, "a", env="HASS_TOKEN=abc\n")
    b = _home(tmp_path, "b", env="OPENAI_API_KEY=sk\n")
    monkeypatch.setattr(ps, "dependency_homes", lambda: [a, b])
    monkeypatch.setattr("pm.install.lazy_installs_allowed", lambda: True)
    installed_into = []

    def install_into(home, **_kw):
        def _install(name):
            installed_into.append((home, name))
            return {"ok": True}
        return _install

    monkeypatch.setattr(lcm_migrate, "_install_into", install_into)
    said = []
    assert lcm.migrate_all_homes(say=said.append) == ["homeassistant"]
    assert installed_into == [(a, "homeassistant")]
    assert len(said) == 1 and str(a) in said[0]


def test_startup_honours_lazy_install_opt_out(tmp_path, monkeypatch):
    home = _home(tmp_path, env="HASS_TOKEN=abc\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    import pm.install
    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: False)
    monkeypatch.setattr(lcm_migrate, "_install_into", lambda h, **_kw: pytest.fail("installed"))
    said = []
    assert lcm.recover_at_startup(say=said.append) == []
    assert "allow_lazy_installs is off" in said[0] and "plugins install homeassistant" in said[0]
    # Once per process per home.
    assert lcm.recover_at_startup(say=said.append) == [] and len(said) == 1


def test_gateway_start_outcome_waits_for_the_first_agent(tmp_path, monkeypatch):
    home = _home(tmp_path, env="HASS_TOKEN=abc\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    import pm.install
    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: True)
    consents = []
    monkeypatch.setattr(lcm_migrate, "_install_into",
                        lambda h, consent=None: consents.append(consent) or (lambda name: {"ok": True}))
    assert lcm.recover_at_startup() == ["homeassistant"]  # gateway start: nobody to tell yet
    # Agent init cannot answer a dependency prompt (the chat input owns the terminal): the feature
    # shipped in core, so its startup install carries consent.
    assert consents == [True]
    said = []
    assert lcm.recover_at_startup(say=said.append) == []  # first agent: delivered, not re-attempted
    assert len(said) == 1 and said[0].startswith("✓ Home Assistant moved out of core")
    assert lcm.recover_at_startup(say=said.append) == [] and len(said) == 1


@pytest.mark.parametrize("gateway_start", [False, True])
def test_an_agent_start_install_of_a_platform_keeps_the_restart_hint(tmp_path, monkeypatch, gateway_start):
    """An agent start keeps its outcome for the next turn someone sees, with the hint to restart the gateway
    serving the home; the gateway's own start loads the platform right after, so it needs none."""
    home = _home(tmp_path, env="HASS_TOKEN=abc\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    import pm.install
    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr(lcm_migrate, "_install_into", lambda h, consent=None: lambda name: {"ok": True})
    monkeypatch.setattr(lcm_migrate, "_gateway_serves", lambda h: True)
    assert lcm.recover_at_startup(gateway_start=gateway_start) == ["homeassistant"]
    kept = lcm_notices._claim_notices(home)
    assert kept[0].startswith("✓ Home Assistant moved out of core")
    assert any("hermes gateway restart" in message for message in kept) is not gateway_start



def test_a_malformed_route_url_does_not_abort_the_home_migration(tmp_path, monkeypatch):
    """`urlparse` raises on an unclosed IPv6 bracket: that one slot is at no host, and the home's other
    features (Home Assistant here) still migrate."""
    home = _home(tmp_path, env="HASS_TOKEN=abc\n", config="model:\n  provider: custom\n  base_url: http://[fe80::1/v1\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    import pm.install
    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr(lcm_migrate, "_install_into", lambda h, consent=None: lambda name: {"ok": True})
    assert lcm.recover_at_startup() == ["homeassistant"]


def test_the_migration_installs_once_so_a_removal_sticks(tmp_path, monkeypatch):
    """At most one automatic install per home: after `hermes plugins remove`, neither `hermes update`
    nor startup reinstalls it. Until an install succeeds (catalog miss, failed install) it retries."""
    import hermes_cli.memory_provider_migration as mpm
    import pm.install
    home = _home(tmp_path, env="HASS_TOKEN=abc\n")
    plugin = home / "plugins" / "homeassistant"
    calls = []

    def install(name):
        calls.append(name)
        plugin.mkdir(parents=True)
        return {"ok": True}

    quiet = lambda message: None
    monkeypatch.setattr(mpm, "catalog_source", lambda name: None)
    assert lcm.migrate_home(home, install=install, say=quiet) == []
    monkeypatch.setattr(mpm, "catalog_source", lambda name: name)
    assert lcm.migrate_home(home, install=lambda n: {"ok": False, "error": "network down"}, say=quiet) == []
    assert lcm.migrate_home(home, install=install, say=quiet) == ["homeassistant"]

    import shutil
    shutil.rmtree(plugin)  # `hermes plugins remove homeassistant`
    assert lcm.migrate_home(home, install=install, say=quiet) == []
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr(lcm_migrate, "_install_into", lambda h, **_kw: install)
    assert lcm.recover_at_startup(say=quiet) == []
    assert calls == ["homeassistant"] and not plugin.exists()


def test_a_failed_startup_install_backs_off_and_reports_one_line(tmp_path, monkeypatch):
    """With the catalog or git unreachable, only the first agent start in a while pays the network
    round trip, and its notice is one line naming the cause; `hermes update` always retries."""
    import hermes_cli.memory_provider_migration as mpm
    import pm.install
    home = _home(tmp_path, env="HASS_TOKEN=abc\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: True)
    lookups = []
    monkeypatch.setattr(mpm, "catalog_source", lambda name: lookups.append(name) or name)
    git_error = ("Could not download the plugin from https://github.com/x/y. Check the address.\n"
                 "Details: Cloning into '/h/plugins/.install-1'...\n"
                 "fatal: unable to access 'https://github.com/x/y/': Could not resolve host: github.com\n")
    failing = lambda name: {"ok": False, "error": git_error}
    monkeypatch.setattr(lcm_migrate, "_install_into", lambda h, **_kw: failing)
    said = []
    assert lcm.recover_at_startup(say=said.append) == []
    assert len(said) == 1 and "\n" not in said[0] and "Could not resolve host: github.com" in said[0]
    assert "plugins install homeassistant" in said[0]

    lcm_migrate._attempted.clear()  # the next `hermes chat` process
    assert lcm.recover_at_startup(say=said.append) == []
    assert lookups == ["homeassistant"] and len(said) == 1
    assert lcm.migrate_home(home, install=failing, say=said.append) == []
    assert lookups == ["homeassistant", "homeassistant"]


def test_repeated_startup_failures_back_off_exponentially(tmp_path, monkeypatch):
    """A home whose install can never succeed (version gate, root-owned plugins dir, no route to
    GitHub) is retried after 1h, 2h, 4h ... up to a week, not every hour forever."""
    import os
    import time

    import hermes_cli.memory_provider_migration as mpm
    import pm.install
    home = _home(tmp_path, env="HASS_TOKEN=abc\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: True)
    attempts = []
    monkeypatch.setattr(lcm_migrate, "_install_into", lambda h, **_kw: lambda n: attempts.append(n) or {"ok": False, "error": "x"})
    stamp = mpm._failure_stamp(home, "homeassistant")

    def start_after(hours: float) -> None:
        then = time.time() - hours * 3600
        os.utime(stamp, (then, then))
        lcm_migrate._attempted.clear()  # a fresh agent/gateway process
        lcm.recover_at_startup(say=lambda _m: None)

    lcm.recover_at_startup(say=lambda _m: None)          # failure 1 → next try after 1h
    start_after(1.5)                                     # failure 2 → next try after 2h
    assert len(attempts) == 2
    start_after(1.5)                                     # inside the 2h window: no network
    assert len(attempts) == 2
    start_after(2.5)                                     # failure 3 → 4h
    start_after(3.5)
    assert len(attempts) == 3
    stamp.write_text("40", encoding="utf-8")             # capped at a week, never overflows
    start_after(24 * 6.9)
    assert len(attempts) == 3
    start_after(24 * 7.1)
    assert len(attempts) == 4
    stamp.write_text("", encoding="utf-8")               # an older Hermes's empty stamp counts once
    start_after(1.5)
    assert len(attempts) == 5


@pytest.mark.parametrize(("auth_json", "config", "in_use"), [
    ('{"providers": {"spotify": {"refresh_token": "r"}}}', "", True),
    ('{"providers": {"spotify": {"access_token": "a"}}}', "", True),
    ("", "platform_toolsets:\n  cli: [hermes-cli, spotify]\n", True),
    ('{"providers": {"spotify": {"client_id": "only-the-app"}}}', "", False),
    ('{"providers": {"nous": {"access_token": "a"}}}', "platform_toolsets:\n  cli: [hermes-cli]\n", False),
])
def test_spotify_in_use_is_a_stored_login_or_the_toolset(tmp_path, auth_json, config, in_use):
    """Core's Spotify tools were opt-in and login-gated: a login in auth.json or the toolset selected is
    use; an app client id alone (or another provider's login) is not."""
    home = _home(tmp_path, config=config)
    if auth_json:
        (home / "auth.json").write_text(auth_json, encoding="utf-8")
    assert lcm.spotify_in_use(home) is in_use


def test_old_spotify_commands_point_at_the_plugin(tmp_path, monkeypatch):
    """`hermes auth spotify` / `hermes spotify` name the new command and how to get it for this home."""
    home = _home(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    hint = lcm.moved_command_hint("hermes auth", "spotify", "status")
    assert "`hermes auth status spotify` is now `hermes spotify status`" in hint
    assert "plugins install spotify" in hint
    assert "plugins install spotify" in lcm.moved_command_hint("hermes", "spotify")
    (home / "plugins" / "spotify").mkdir(parents=True)  # installed but disabled
    assert "plugins enable spotify" in lcm.moved_command_hint("hermes", "spotify")
    assert lcm.moved_command_hint("hermes", "honcho") == ""


def test_old_mcp_serve_spelling_names_the_plugin_command(tmp_path, monkeypatch, capsys):
    """`hermes mcp serve` (what MCP client configs launch) exits 2 with the new spelling and the install
    line on stderr, never on stdout (the MCP wire); once the plugin is installed only the spelling."""
    import sys

    from hermes_cli import main as main_mod
    home = _home(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(sys, "argv", ["hermes", "mcp", "serve", "--tools"])
    parser, _ = main_mod._build_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["mcp", "serve", "--tools"])
    out, err = capsys.readouterr()
    assert exc.value.code == 2 and out == ""
    assert "`hermes mcp serve` is now `hermes mcp-serve`" in err
    assert "plugins install mcp-serve" in err
    (home / "plugins" / "mcp-serve").mkdir(parents=True)
    hint = lcm.moved_command_hint("hermes mcp", "serve")
    assert "is now `hermes mcp-serve`" in hint and "install" not in hint


def test_mcp_serve_is_never_installed_automatically(tmp_path):
    """MCP clients live outside Hermes, so no home shows the feature in use: hint only, no install."""
    installs = []
    home = _home(tmp_path, config="mcp_servers:\n  hermes:\n    command: hermes\n    args: [mcp, serve]\n")
    assert lcm.migrate_home(home, install=lambda name: installs.append(name) or {"ok": True},
                            say=lambda _m: None) == []
    assert installs == []


_LANGFUSE_KEYS_ENV = "HERMES_LANGFUSE_PUBLIC_KEY=pk-lf-x\nHERMES_LANGFUSE_SECRET_KEY=sk-lf-x\n"


@pytest.mark.parametrize(("config", "managed", "in_use"), [
    ("plugins:\n  enabled: [observability/langfuse]\n", "", True),
    ("plugins:\n  enabled: [langfuse]\n", "", True),                   # legacy bare name the loader accepted
    ("plugins:\n  enabled: [observability/langfuse]\n  disabled: [langfuse]\n", "", False),  # disabled wins
    ("plugins:\n  enabled: [other]\n", "", False),
    ("", "", False),                                                   # keys alone: it was opt-in
    ("", "plugins:\n  enabled: [observability/langfuse]\n", True),     # an administrator's pinned list
])
def test_langfuse_in_use_is_the_bundled_plugin_enabled(tmp_path, monkeypatch, config, managed, in_use):
    home = _home(tmp_path, env=_LANGFUSE_KEYS_ENV, config=config)
    managed_dir = tmp_path / "managed"
    managed_dir.mkdir()
    if managed:
        (managed_dir / "config.yaml").write_text(managed, encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed_dir))
    assert lcm.langfuse_in_use(home) is in_use


def test_old_langfuse_plugin_key_keeps_naming_the_catalog_plugin(tmp_path, monkeypatch):
    """`observability/langfuse` (every pre-move doc, an administrator's pinned list) names the install
    while the plugin is absent, and selects/resolves the installed plugin once it is there."""
    from hermes_cli.plugins_cmd import _find_plugin_entry, _unknown_plugin_message
    from hermes_cli.plugins_discovery import IN_BOTH_LISTS, gate_manifest
    from hermes_cli.plugins_manifest import PluginManifest
    home = _home(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("observability/langfuse", "langfuse"):
        message = _unknown_plugin_message(name)
        assert "moved out of core into the 'langfuse' plugin" in message
        assert "hermes plugins install langfuse" in message
    assert "moved out of core" not in _unknown_plugin_message("nonexistent")

    plugin_dir = home / "plugins" / "langfuse"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text("name: langfuse\nversion: 2.0.0\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    assert _find_plugin_entry("observability/langfuse")[5] == "langfuse"
    manifest = PluginManifest(name="langfuse", source="user", path=str(plugin_dir), key="langfuse")
    assert gate_manifest(manifest, set(), {"observability/langfuse"}).action == "load"
    # The old key in plugins.disabled still names the plugin, so with the new key enabled both lists do.
    assert gate_manifest(manifest, {"observability/langfuse"}, {"langfuse"}).error == IN_BOTH_LISTS
    assert gate_manifest(manifest, {"observability/langfuse"}, None).error == "disabled via config"


@pytest.mark.parametrize("watched", [False, True], ids=["gateway-start", "watched-start"])
def test_a_start_reports_a_row_once_when_its_pass_repeats(tmp_path, monkeypatch, caplog, watched):
    """A catalog miss stamps the row's failure marker, which changes the settings fingerprint, so the start
    makes a second pass. That pass must not report the same row again: one line in the log and one for the user."""
    import logging
    import hermes_cli.memory_provider_migration as mpm
    import pm.install
    home = _home(tmp_path, env="HASS_TOKEN=abc\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr(mpm, "catalog_source", lambda name: None)
    said = []
    with caplog.at_level(logging.WARNING, logger=lcm.__name__):
        assert lcm.recover_at_startup(say=said.append if watched else None, gateway_start=True) == []
    told = said if watched else lcm_notices._claim_notices(home)
    assert len(told) == 1 and "cannot find in the plugin catalog" in told[0]
    assert len([r for r in caplog.records if "cannot find in the plugin catalog" in r.getMessage()]) == 1


def test_a_gateway_that_keeps_restarting_backs_off_a_failing_platform_install_and_says_why(tmp_path, monkeypatch):
    """#167508: a platform plugin whose install failed was retried on every gateway start (seven a day on a
    Store build the Desktop restarts), each with the same warning. A gateway start retries once inside the
    backoff, then waits it out like any start and tells the user once why the platform stays off."""
    import hermes_cli.memory_provider_migration as mpm
    import pm.install
    home = _home(tmp_path, env="HASS_TOKEN=abc\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr(mpm, "catalog_source", lambda name: "https://catalog.invalid")
    tries: list[str] = []
    monkeypatch.setattr(lcm_migrate, "_install_into", lambda home, **kw: lambda name, *a, **k: (
        tries.append(name) or {"ok": False, "error": "uv lock exited 1: git fetch: Recv failure: Connection was reset"}))
    told: list[str] = []
    for _ in range(4):  # four gateway starts, each a new process
        lcm_migrate._attempted.clear()
        lcm_migrate._attempted_with.clear()
        lcm.recover_at_startup(say=told.append, gateway_start=True)

    assert len(tries) == 2, tries
    assert len([m for m in told if "waits longer between automatic tries" in m]) == 1, told


def test_unattended_update_fetches_no_left_core_plugin_where_lazy_installs_are_off(tmp_path, monkeypatch):
    """Without a terminal, ``migrate_all_homes`` must honour each home's ``security.allow_lazy_installs``:
    dependency consent alone does not gate plugins with no extra deps, so a lazy-off profile gets its
    install command instead of fetched plugin code."""
    import io

    root = tmp_path / ".hermes"
    work = root / "profiles" / "work"
    work.mkdir(parents=True)
    (root / "config.yaml").write_text("{}\n", encoding="utf-8")
    (work / "config.yaml").write_text(
        "platforms:\n  homeassistant:\n    enabled: true\nsecurity:\n  allow_lazy_installs: false\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    monkeypatch.setattr("pm.plugins_state.dependency_homes", lambda: [work])

    class _NonTty(io.StringIO):
        def isatty(self):
            return False

    monkeypatch.setattr("sys.stdin", _NonTty())
    monkeypatch.setattr("sys.stdout", _NonTty())
    installs: list[str] = []
    monkeypatch.setattr(lcm_migrate, "_install_into", lambda home, **_kw: lambda n: installs.append(n) or {"ok": True})
    # Nor does the update wait for another installer (up to 15 minutes) on behalf of a home it must refuse.
    monkeypatch.setattr("hermes_cli.default_plugins.installer_lock", lambda _wait: pytest.fail("waited for the lock"))
    said: list[str] = []
    assert lcm.migrate_all_homes(say=said.append) == []
    assert installs == [] and not (work / "plugins").exists()
    assert any("allow_lazy_installs is off" in line and "`hermes -p work plugins install homeassistant`" in line
               for line in said), said


@pytest.mark.parametrize("path", ["startup", "platform", "update"])
def test_lazy_installs_turned_off_while_waiting_for_the_installer_lock_installs_nothing(tmp_path, monkeypatch, path):
    """Turning ``security.allow_lazy_installs`` off while a left-core migration waits on ``installer_lock``
    must be caught under the lock so no plugin code is fetched, no failure backoff is stamped, and the
    user gets the profile's install command instead."""
    import io
    import threading
    from contextlib import contextmanager
    from hermes_cli import default_plugins
    import hermes_cli.memory_provider_migration as mpm

    root = tmp_path / ".hermes"
    work = root / "profiles" / "work"
    work.mkdir(parents=True)
    (root / "config.yaml").write_text("{}\n", encoding="utf-8")
    allowed = "platforms:\n  homeassistant:\n    enabled: true\nsecurity:\n  allow_lazy_installs: true\n"
    (work / "config.yaml").write_text(allowed, encoding="utf-8")
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(work if path != "update" else root))
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    monkeypatch.setattr("pm.plugins_state.dependency_homes", lambda: [work])

    class _NonTty(io.StringIO):
        def isatty(self):
            return False

    monkeypatch.setattr("sys.stdin", _NonTty())
    monkeypatch.setattr("sys.stdout", _NonTty())
    installs: list[str] = []
    monkeypatch.setattr(lcm_migrate, "_install_into", lambda home, **_kw: lambda n: installs.append(n) or {"ok": True})

    held = threading.Event()
    reached = threading.Event()
    real_lock = default_plugins.installer_lock

    @contextmanager
    def spy_lock(wait):
        reached.set()
        with real_lock(wait):
            yield

    monkeypatch.setattr(default_plugins, "installer_lock", spy_lock)

    def other_installer():
        with real_lock(5):
            held.set()
            reached.wait(10)
            (work / "config.yaml").write_text(allowed.replace("true", "false"), encoding="utf-8")

    holder = threading.Thread(target=other_installer)
    holder.start()
    assert held.wait(10)
    said: list[str] = []
    try:
        if path == "startup":
            assert lcm.recover_at_startup(say=said.append) == []
        elif path == "platform":
            lcm_migrate._recover_platform_plugin(work, lcm_migrate._platform_feature("homeassistant"), say=said.append)
        else:
            assert lcm.migrate_all_homes(say=said.append) == []
    finally:
        reached.set()
        holder.join(10)

    assert installs == [] and not (work / "plugins").exists()
    assert any("allow_lazy_installs is off" in line and "`hermes -p work plugins install homeassistant`" in line
               for line in said), said
    assert not mpm._failure_stamp(work, "homeassistant").exists()


def test_unattended_update_under_lock_refusal_does_not_abort_sibling_profile(tmp_path, monkeypatch):
    """When one profile turns ``security.allow_lazy_installs`` off while waiting on ``installer_lock``,
    its refusal only skips that profile and sibling profiles in the same plugin group still migrate."""
    import io
    from hermes_cli import default_plugins

    root = tmp_path / ".hermes"
    first = root / "profiles" / "first"
    second = root / "profiles" / "second"
    for home in (first, second):
        home.mkdir(parents=True)
        (home / "config.yaml").write_text(
            "platforms:\n  homeassistant:\n    enabled: true\nsecurity:\n  allow_lazy_installs: true\n",
            encoding="utf-8",
        )
    (root / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    monkeypatch.setattr("pm.plugins_state.dependency_homes", lambda: [first, second])

    class _NonTty(io.StringIO):
        def isatty(self):
            return False

    monkeypatch.setattr("sys.stdin", _NonTty())
    monkeypatch.setattr("sys.stdout", _NonTty())

    real_lock = default_plugins.installer_lock
    entered: list[int] = []

    def flipping_lock(wait):
        if not entered:
            (first / "config.yaml").write_text(
                "platforms:\n  homeassistant:\n    enabled: true\nsecurity:\n  allow_lazy_installs: false\n",
                encoding="utf-8",
            )
        entered.append(1)
        return real_lock(wait)

    monkeypatch.setattr(default_plugins, "installer_lock", flipping_lock)
    installed: list[Path] = []
    monkeypatch.setattr(
        lcm_migrate, "_install_into",
        lambda home, **_kw: lambda name: installed.append(home) or {"ok": True},
    )
    said: list[str] = []

    def say(line):
        said.append(line)
        if "allow_lazy_installs is off" in line:  # turned back on at once: the refusal is still one home's own
            (first / "config.yaml").write_text((second / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8")

    assert lcm.migrate_all_homes(say=say) == ["homeassistant"]
    assert installed == [second]
    assert not any("was not installed for" in line for line in said), said
