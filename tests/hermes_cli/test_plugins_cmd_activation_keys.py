"""Plugin activation writes and reads the SAME key on every surface (#27548, #73131, #82898).

Runs the real ``hermes_cli.plugins_cmd`` commands against a temp HERMES_HOME and checks the verdict
through the loader's own gate (``plugins_discovery.gate_manifest``) — never by re-reading the list
the command just wrote.
"""

from __future__ import annotations

import json

import pytest

from hermes_cli import default_plugins, managed_scope, plugins_admission, plugins_cmd
from hermes_cli.config import load_config, save_config
from hermes_cli.plugins_cmd_toggle import _persist_plugin_selection
from hermes_cli.plugins_discovery import collect_directory_manifests, gate_manifest
from hermes_cli.profiles_run_elsewhere import mark_profile_run_elsewhere
from plugins.plugin_loader import read_plugin_choice


def _write_plugin(root, rel, name, extra=""):
    d = root / rel
    d.mkdir(parents=True)
    (d / "plugin.yaml").write_text(f"name: {name}\nversion: '1.0'\n{extra}", encoding="utf-8")
    (d / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    return d


def _write_tool_plugin(root, name):
    """User plugin registering one tool in its own toolset, WITHOUT ``provides_tools`` in plugin.yaml."""
    d = _write_plugin(root, name, name)
    (d / "__init__.py").write_text(
        "def register(ctx):\n"
        f"    ctx.register_tool(name='{name}_tool', toolset='{name}_ts', handler=lambda args, **kw: '{{}}',\n"
        f"                      schema={{'name': '{name}_tool', 'description': 'probe', 'parameters': {{'type': 'object', 'properties': {{}}}}}})\n",
        encoding="utf-8")
    return d


@pytest.fixture
def home(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes-home"
    (hermes_home / "plugins").mkdir(parents=True)
    (hermes_home / "config.yaml").write_text("plugins:\n  enabled: []\n  disabled: []\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    return hermes_home


@pytest.fixture(autouse=True)
def _commit_plugin_selection_without_building_an_environment(monkeypatch):
    """These tests cover selection keys; PM's real publication path has its own integration tests."""
    def admit(enabled, disabled, **_kwargs):
        cfg = load_config()
        cfg["plugins"] = {"enabled": sorted(enabled), "disabled": sorted(disabled)}
        save_config(cfg)

    monkeypatch.setattr("hermes_cli.plugins_admission.admit_plugin_set_change", admit)


def _lists():
    plugins = load_config().get("plugins") or {}
    return set(plugins.get("enabled") or []), set(plugins.get("disabled") or [])


@pytest.fixture
def flat_alias_plugin(home):
    return _write_plugin(home / "plugins", "dir-alias-plugin", "manifest-alias-plugin")


def test_alias_gap_cli_enable_clears_flat_directory_name(flat_alias_plugin):
    cfg = load_config()
    cfg["plugins"] = {"enabled": ["manifest-alias-plugin"], "disabled": ["dir-alias-plugin"]}
    save_config(cfg)
    assert read_plugin_choice().is_disabled(flat_alias_plugin, "dir-alias-plugin")

    plugins_cmd.cmd_enable("manifest-alias-plugin")

    assert _lists() == ({"manifest-alias-plugin"}, set())
    assert not read_plugin_choice().is_disabled(flat_alias_plugin, "dir-alias-plugin")


def test_alias_gap_cli_disable_clears_flat_directory_name(flat_alias_plugin):
    cfg = load_config()
    cfg["plugins"] = {"enabled": ["dir-alias-plugin", "manifest-alias-plugin"], "disabled": []}
    save_config(cfg)

    plugins_cmd.cmd_disable("manifest-alias-plugin")

    assert _lists() == (set(), {"manifest-alias-plugin"})


def test_alias_gap_entrypoint_target_is_not_an_alias():
    entries = [("ep", "1.0", "", "entrypoint", "pkg.mod:register", "ep")]
    assert plugins_cmd._plugin_aliases("ep", entries=entries) == {"ep"}


@pytest.fixture
def exact_key_collision_plugins(home):
    _write_plugin(home / "plugins", "my-provider", "my-provider")
    _write_plugin(home / "plugins", "REPO/plugin", "my-provider")


def test_alias_gap_nested_enable_preserves_exact_key_collision(exact_key_collision_plugins, monkeypatch):
    cfg = load_config()
    cfg["plugins"] = {"enabled": [], "disabled": ["my-provider"]}
    save_config(cfg)
    settled = set()
    admit = plugins_admission.admit_plugin_set_change

    def capture_admission(enabled, disabled, **kwargs):
        settled.update(kwargs["settled"])
        return admit(enabled, disabled, **kwargs)

    monkeypatch.setattr(plugins_admission, "admit_plugin_set_change", capture_admission)
    plugins_cmd.cmd_enable("REPO/plugin")

    enabled, disabled = _lists()
    assert (enabled, disabled, settled & {"my-provider"}) == ({"REPO/plugin"}, {"my-provider"}, set())
    keys = {"my-provider", "REPO/plugin"}
    manifests = {manifest.key: manifest for manifest in collect_directory_manifests()}
    assert gate_manifest(manifests["REPO/plugin"], disabled, enabled, keys=keys).action == "load"
    assert gate_manifest(manifests["my-provider"], disabled, enabled, keys=keys).error == "disabled via config"


def test_alias_gap_nested_disable_preserves_exact_key_collision(exact_key_collision_plugins):
    cfg = load_config()
    cfg["plugins"] = {"enabled": ["my-provider", "REPO/plugin"], "disabled": []}
    save_config(cfg)

    plugins_cmd.cmd_disable("REPO/plugin")

    assert _lists() == ({"my-provider"}, {"REPO/plugin"})


@pytest.fixture
def colliding_alias_plugins(home):
    _write_plugin(home / "plugins", "foo", "bar")
    _write_plugin(home / "plugins", "other-foo", "foo")


def test_alias_gap_cli_enable_preserves_other_plugin_key(colliding_alias_plugins, monkeypatch):
    cfg = load_config()
    cfg["plugins"] = {"enabled": ["foo"], "disabled": ["foo"]}
    save_config(cfg)
    settled = set()
    admit = plugins_admission.admit_plugin_set_change

    def capture_admission(enabled, disabled, **kwargs):
        settled.update(kwargs["settled"])
        return admit(enabled, disabled, **kwargs)

    monkeypatch.setattr(plugins_admission, "admit_plugin_set_change", capture_admission)
    plugins_cmd.cmd_enable("bar")

    assert (_lists(), settled) == (({"bar", "foo"}, {"foo"}), {"bar"})


def test_alias_gap_cli_disable_preserves_other_plugin_key(colliding_alias_plugins):
    cfg = load_config()
    cfg["plugins"] = {"enabled": ["bar", "foo"], "disabled": []}
    save_config(cfg)

    plugins_cmd.cmd_disable("bar")

    assert _lists() == ({"foo"}, {"bar"})


def test_alias_gap_cli_disable_recomputes_aliases_after_wait(home, monkeypatch):
    _write_plugin(home / "plugins", "foo", "bar")
    cfg = load_config()
    cfg["plugins"] = {"enabled": ["bar"], "disabled": []}
    save_config(cfg)

    def finish_install(_wait, *, on_wait):
        _write_plugin(home / "plugins", "other-foo", "foo")
        updated = load_config()
        updated["plugins"] = {"enabled": ["bar", "foo"], "disabled": []}
        save_config(updated)
        return True

    monkeypatch.setattr(default_plugins, "wait_out_other_pass", finish_install)
    plugins_cmd.cmd_disable("bar")

    assert _lists() == ({"foo"}, {"bar"})


@pytest.mark.parametrize(("directory", "key", "other_directory"), [
    ("x/foo", "x/foo", "foo"),
    ("foo", "a", "x/foo"),
])
def test_alias_gap_cli_enable_preserves_shared_spelling(home, monkeypatch, directory, key, other_directory):
    other = _write_plugin(home / "plugins", other_directory, "b")
    _write_plugin(home / "plugins", directory, "a")
    cfg = load_config()
    cfg["plugins"] = {"enabled": [], "disabled": ["foo"]}
    save_config(cfg)
    settled = set()
    admit = plugins_admission.admit_plugin_set_change

    def capture_admission(enabled, disabled, **kwargs):
        settled.update(kwargs["settled"])
        return admit(enabled, disabled, **kwargs)

    monkeypatch.setattr(plugins_admission, "admit_plugin_set_change", capture_admission)
    if other_directory == "foo":
        assert read_plugin_choice().is_disabled(other, "foo")

    plugins_cmd.cmd_enable("a")

    assert (_lists(), settled) == (({key}, {"foo"}), {key, "a"})
    if other_directory == "foo":
        assert read_plugin_choice().is_disabled(other, "foo")


@pytest.mark.parametrize(("directory", "key", "other_directory"), [
    ("x/foo", "x/foo", "foo"),
    ("foo", "a", "x/foo"),
])
def test_alias_gap_cli_disable_preserves_shared_spelling(home, directory, key, other_directory):
    _write_plugin(home / "plugins", other_directory, "b")
    _write_plugin(home / "plugins", directory, "a")
    cfg = load_config()
    cfg["plugins"] = {"enabled": [key, "foo"], "disabled": []}
    save_config(cfg)

    plugins_cmd.cmd_disable("a")

    assert _lists() == ({"foo"}, {key})


def test_alias_gap_direct_enable_clears_and_settles_legacy_spellings(home, monkeypatch):
    cfg = load_config()
    cfg["plugins"] = {"enabled": [], "disabled": ["qqbot", "platforms/qqbot"]}
    save_config(cfg)
    settled = set()
    admit = plugins_admission.admit_plugin_set_change

    def capture_admission(enabled, disabled, **kwargs):
        settled.update(kwargs["settled"])
        return admit(enabled, disabled, **kwargs)

    monkeypatch.setattr(plugins_admission, "admit_plugin_set_change", capture_admission)
    plugins_cmd._set_plugin_enabled("qqbot-platform", enable=True)

    assert _lists() == ({"qqbot-platform"}, set())
    assert {"qqbot-platform", "qqbot", "platforms/qqbot"} <= settled


@pytest.mark.parametrize("unless_disabled", [True, False])
def test_alias_gap_direct_enable_respects_flat_directory_name(flat_alias_plugin, unless_disabled):
    cfg = load_config()
    cfg["plugins"] = {"enabled": [], "disabled": ["dir-alias-plugin"]}
    save_config(cfg)

    result = plugins_cmd._set_plugin_enabled(
        "manifest-alias-plugin", enable=True, unless_disabled=unless_disabled
    )

    assert result is (not unless_disabled)
    expected = (set(), {"dir-alias-plugin"}) if unless_disabled else ({"manifest-alias-plugin"}, set())
    assert _lists() == expected


def test_alias_gap_direct_disable_clears_legacy_spellings(home):
    cfg = load_config()
    cfg["plugins"] = {"enabled": ["qqbot", "platforms/qqbot"], "disabled": []}
    save_config(cfg)

    plugins_cmd._set_plugin_enabled("qqbot-platform", enable=False)

    assert _lists() == (set(), {"qqbot-platform"})


def test_alias_gap_exact_enable_preserves_unlisted_alias(flat_alias_plugin):
    cfg = load_config()
    cfg["plugins"] = {"enabled": [], "disabled": ["dir-alias-plugin"]}
    save_config(cfg)

    plugins_cmd._set_plugin_enabled(
        "manifest-alias-plugin",
        enable=True,
        aliases=("manifest-alias-plugin",),
        exact=True,
    )

    assert _lists() == ({"manifest-alias-plugin"}, {"dir-alias-plugin"})


def test_alias_gap_together_enable_clears_and_settles_flat_directory_name(flat_alias_plugin, monkeypatch):
    cfg = load_config()
    cfg["plugins"] = {"enabled": [], "disabled": ["dir-alias-plugin"]}
    save_config(cfg)
    settled = set()
    admit = plugins_admission.admit_plugin_set_change

    def capture_admission(enabled, disabled, **kwargs):
        settled.update(kwargs["settled"])
        return admit(enabled, disabled, **kwargs)

    monkeypatch.setattr(plugins_admission, "admit_plugin_set_change", capture_admission)
    with plugins_admission.enable_queue().arriving() as arrived:
        plugins_cmd._set_plugin_enabled("manifest-alias-plugin", enable=True, together=arrived)

    assert _lists() == ({"manifest-alias-plugin"}, set())
    assert {"manifest-alias-plugin", "dir-alias-plugin"} <= settled


@pytest.fixture
def left_core_copy_plugins(home):
    _write_plugin(home / "plugins", "google-meet", "google-meet")
    _write_plugin(home / "plugins", "google_meet", "google_meet")


def test_alias_gap_enable_legacy_copy_keeps_catalog_plugin_disabled(left_core_copy_plugins):
    cfg = load_config()
    cfg["plugins"] = {"enabled": [], "disabled": ["google-meet"]}
    save_config(cfg)

    plugins_cmd._set_plugin_enabled("google_meet", enable=True)

    enabled, disabled = _lists()
    assert (enabled, disabled) == ({"google_meet"}, {"google-meet"})
    manifests = {manifest.key: manifest for manifest in collect_directory_manifests()}
    assert gate_manifest(manifests["google-meet"], disabled, enabled, keys=set(manifests)).error


def test_alias_gap_disable_legacy_copy_keeps_catalog_plugin_listed(left_core_copy_plugins):
    cfg = load_config()
    cfg["plugins"] = {"enabled": ["google-meet", "google_meet"], "disabled": []}
    save_config(cfg)

    plugins_cmd._set_plugin_enabled("google_meet", enable=False)

    assert _lists() == ({"google-meet"}, {"google_meet"})


def test_alias_gap_disable_catalog_plugin_clears_legacy_key_matching_keyed_identity(left_core_copy_plugins):
    """While ``keyed_identity("google-meet", ...)`` includes ``google_meet``, disabling
    ``google-meet`` clears ``google_meet`` from ``plugins.enabled`` so ``gate_manifest``
    reports "disabled via config" instead of flagging ``google-meet`` in both lists.
    """
    cfg = load_config()
    cfg["plugins"] = {"enabled": ["google-meet", "google_meet"], "disabled": []}
    save_config(cfg)

    plugins_cmd._set_plugin_enabled("google-meet", enable=False)

    enabled, disabled = _lists()
    assert (enabled, disabled) == (set(), {"google-meet"})
    manifests = {manifest.key: manifest for manifest in collect_directory_manifests()}
    gate = gate_manifest(manifests["google-meet"], disabled, enabled, keys=set(manifests))
    assert gate.action == "placeholder" and gate.error == "disabled via config"


def test_disable_bundled_platform_by_manifest_name_gates_the_loader(home):
    """`hermes plugins disable photon-platform` must produce a key the loader's gate matches; the
    CLI wrote ``platforms/photon`` while discovery keyed the adapter ``photon-platform``."""
    plugins_cmd.cmd_disable("photon-platform")

    enabled, disabled = _lists()
    photon = next(m for m in collect_directory_manifests() if m.name == "photon-platform")
    gate = gate_manifest(photon, disabled, enabled)
    assert gate.action == "placeholder" and gate.error == "disabled via config"
    # And the key the CLI persists IS the loader's key — not merely an alias of it.
    assert photon.key in disabled


def test_dashboard_toggle_writes_canonical_key_and_clears_stale_aliases(home):
    """A toggle by bare leaf or manifest name must land on the canonical key; a stale key in
    ``disabled`` outranks a manifest-name entry in ``enabled``, so writing the raw identifier
    reported success while the plugin stayed off."""
    _write_plugin(home / "plugins", "obs/zzprobe", "zz-probe-manifest")
    cfg = load_config()
    cfg["plugins"]["disabled"] = ["obs/zzprobe"]
    save_config(cfg)

    result = plugins_cmd.dashboard_set_agent_plugin_enabled("zzprobe", enabled=True)

    # The enable also loads the plugin now (#87770): with no gateway answering, a restart is still the
    # honest hint and the activation summary rides along.
    assert {k: result[k] for k in ("ok", "name", "unchanged", "restart_required")} == {
        "ok": True, "name": "obs/zzprobe", "unchanged": False, "restart_required": True}
    assert result["gateway_reloaded"] is False
    enabled, disabled = _lists()
    assert enabled == {"obs/zzprobe"} and disabled == set()
    manifest = next(m for m in collect_directory_manifests() if m.name == "zz-probe-manifest")
    assert gate_manifest(manifest, disabled, enabled).action == "load"
    # Same state requested again by manifest name: nothing to write, no restart to announce.
    again = plugins_cmd.dashboard_set_agent_plugin_enabled("zz-probe-manifest", enabled=True)
    assert again["unchanged"] is True and again["restart_required"] is False


def test_dashboard_enable_on_a_fresh_config_keeps_the_core_tools(home):
    """Desktop/TUI/dashboard enable with no saved ``platform_toolsets`` must not write one: the old
    seed ``platform_toolsets.cli: [<plugin_ts>]`` replaced the ``hermes-cli`` composite, so the model
    lost every built-in tool (27 -> 2, no ``terminal``). The plugin toolset is on by default anyway."""
    from tools.toolsets import _get_platform_tools
    from tools.registry import registry

    _write_tool_plugin(home / "plugins", "zzseed")
    try:
        assert plugins_cmd.dashboard_set_agent_plugin_enabled("zzseed", enabled=True)["ok"] is True
        cfg = load_config()
        assert not cfg.get("platform_toolsets")
        assert {"terminal", "file", "zzseed_ts"} <= _get_platform_tools(cfg, "cli")
    finally:
        registry.deregister("zzseed_tool")


def _restart_backend():
    """A new process: no plugin manager has scanned yet and no plugin tool is registered."""
    from hermes_cli.plugins import _reset_plugin_managers_for_tests
    from tools.registry import registry

    _reset_plugin_managers_for_tests()
    registry.deregister("zzre_tool")


def _saved_cli_list():
    return load_config()["platform_toolsets"]["cli"]


@pytest.fixture
def saved_list_plugin(home):
    """An enabled tool plugin on a config whose tool picker was saved (explicit ``platform_toolsets``)."""
    _write_tool_plugin(home / "plugins", "zzre")
    cfg = load_config()
    cfg["plugins"]["enabled"] = ["zzre"]
    cfg["platform_toolsets"] = {"cli": ["hermes-cli", "zzre_ts"]}
    save_config(cfg)
    yield
    _restart_backend()


def test_dashboard_reenable_restores_the_toolset_in_a_saved_list(saved_list_plugin):
    """Desktop/TUI/dashboard disable drops the plugin toolset from a saved list; re-enabling from a
    backend that scanned while the plugin was off must add it back. The toggle ran before the plugin
    loaded, found no registered tool, and left the plugin enabled with its tools off."""
    from hermes_cli.plugins import discover_plugins

    discover_plugins()  # long-lived backend: scanned while the plugin was on
    assert plugins_cmd.dashboard_set_agent_plugin_enabled("zzre", enabled=False)["ok"] is True
    assert _saved_cli_list() == ["hermes-cli"]

    _restart_backend()
    discover_plugins()  # the backend now holds only a placeholder for the disabled plugin
    assert plugins_cmd.dashboard_set_agent_plugin_enabled("zzre", enabled=True)["ok"] is True
    assert _saved_cli_list() == ["hermes-cli", "zzre_ts"]


def test_cli_disable_and_enable_round_trip_the_toolset_in_a_saved_list(saved_list_plugin):
    """``hermes plugins disable`` / ``enable`` edit a saved list the same way the dashboard does, each
    in its own process; they never touched it, so a toolset the dashboard dropped stayed off."""
    plugins_cmd.cmd_disable("zzre")
    assert _saved_cli_list() == ["hermes-cli"]

    _restart_backend()
    plugins_cmd.cmd_enable("zzre")
    assert _saved_cli_list() == ["hermes-cli", "zzre_ts"]


def test_cli_enable_on_a_fresh_config_writes_no_toolset_list(home):
    """No saved ``platform_toolsets``: enable must not seed one (it would replace the core composite)."""
    _write_tool_plugin(home / "plugins", "zzre")
    plugins_cmd.cmd_enable("zzre")
    plugins_cmd.cmd_disable("zzre")
    assert not load_config().get("platform_toolsets")
    _restart_backend()


def test_plugin_in_both_lists_warns_instead_of_silent_debug_skip(home):
    """A plugin listed in both plugins.enabled and plugins.disabled loads nowhere silently (#131980):
    the disable still wins, but the gate must surface the contradiction at WARNING with both config
    keys named, instead of the DEBUG skip that is invisible during normal operation."""
    import logging

    _write_plugin(home / "plugins", "obs/intake", "intake-probe")
    manifest = next(m for m in collect_directory_manifests() if m.name == "intake-probe")

    conflicting = gate_manifest(manifest, {"obs/intake"}, {"obs/intake"})
    assert conflicting.action == "placeholder"
    assert conflicting.error == "listed in both plugins.enabled and plugins.disabled — disabled wins"
    assert conflicting.log[0] == logging.WARNING
    assert "plugins.enabled" in conflicting.log[1] and "plugins.disabled" in conflicting.log[1]

    # Cross-form contradiction (path key in one list, manifest name in the other) is caught too —
    # the gate matches either identifier, so the warning must not depend on identical spelling.
    cross = gate_manifest(manifest, {"obs/intake"}, {"intake-probe"})
    assert cross.log[0] == logging.WARNING

    # A plain disable with no overlap stays a quiet DEBUG skip — no behavior change.
    plain = gate_manifest(manifest, {"obs/intake"}, {"other/plugin"})
    assert plain.error == "disabled via config" and plain.log[0] == logging.DEBUG


def test_status_reports_bundled_defaults_and_the_live_memory_provider(home):
    """Bundled backends (auto-load) and the plugin selected by ``memory.provider`` run without a
    ``plugins.enabled`` entry; status must not call them "not enabled" (#73131, #82898)."""
    _write_plugin(home / "plugins", "fakemem", "fakemem", "kind: exclusive\n")
    cfg = load_config()
    cfg["memory"] = {"provider": "fakemem"}
    save_config(cfg)
    enabled, disabled = plugins_cmd._get_enabled_set(), plugins_cmd._get_disabled_set()
    active = plugins_cmd._category_active_names()

    by_key = {e[5]: e for e in plugins_cmd._discover_all_plugins()}
    for key in ("web/firecrawl", "fakemem"):
        name, _v, _d, source, dir_path, _k = by_key[key]
        status = plugins_cmd._plugin_status(name, enabled, disabled, key=key, source=source, dir_path=dir_path,
                                            active=active)
        assert status == "enabled", key
    # An explicit disable still wins over both defaults.
    assert plugins_cmd._plugin_status("fakemem", enabled, {"fakemem"}, key="fakemem", source="user",
                                      active=active) == "disabled"


def test_status_matches_the_loader_for_a_user_installed_model_provider(home):
    """``gate_manifest`` loads a model provider from any source without a ``plugins.enabled`` entry, so
    status (and the Desktop Plugins switch) must not report a user-installed one as "not enabled"; a
    user standalone plugin stays opt-in."""
    _write_plugin(home / "plugins", "fakeprov", "fakeprov", "kind: model-provider\n")
    _write_plugin(home / "plugins", "fakestand", "fakestand", "")
    enabled, disabled = plugins_cmd._get_enabled_set(), plugins_cmd._get_disabled_set()
    by_key = {e[5]: e for e in plugins_cmd._discover_all_plugins()}
    status = {}
    for key in ("fakeprov", "fakestand"):
        name, _v, _d, source, dir_path, _k = by_key[key]
        status[key] = plugins_cmd._plugin_status(name, enabled, disabled, key=key, source=source, dir_path=dir_path)
    assert status == {"fakeprov": "enabled", "fakestand": "not enabled"}
    name, _v, _d, source, dir_path, _k = by_key["fakeprov"]
    assert plugins_cmd._plugin_status(name, enabled, {"fakeprov"}, key="fakeprov", source=source,
                                      dir_path=dir_path) == "disabled"


def test_status_enables_a_user_model_provider_only_where_provider_discovery_imports_it(home):
    """providers/ discovery imports every ``plugins/model-providers/<name>/`` child, but a flat
    ``plugins/<name>/`` one only when it declares exactly ``kind: model-provider``. A provider in a
    category directory, or flat with a differently-cased kind, never loads, so status must not call
    it enabled. A non-provider under ``model-providers/`` is imported but never registered."""
    import providers

    for rel, kind in (("flatprov", "model-provider"), ("model-providers/subprov", "model-provider"),
                      ("model-providers/subcaps", "MODEL-PROVIDER"), ("custom/nestedprov", "model-provider"),
                      ("model-providers/substand", "standalone"), ("capsprov", "MODEL-PROVIDER")):
        d = _write_plugin(home / "plugins", rel, rel.rsplit("/", 1)[-1], f"kind: {kind}\n")
        (d / "__init__.py").write_text(f"open({str(d / 'imported')!r}, 'w').close()\n", encoding="utf-8")
    providers._scan_home_layer(providers._HomeLayer(), str(home))

    rows = {e[5]: e for e in plugins_cmd._discover_all_plugins() if e[3] == "user"}
    imported = {key: (row[4] / "imported").exists() for key, row in rows.items()}
    assert imported == {"flatprov": True, "model-providers/subprov": True, "model-providers/subcaps": True,
                        "model-providers/substand": True, "custom/nestedprov": False, "capsprov": False}
    status = {key: plugins_cmd._plugin_status(row[0], set(), set(), key=key, source=row[3], dir_path=row[4])
              == "enabled" for key, row in rows.items()}
    assert status == {**imported, "model-providers/substand": False}


@pytest.fixture
def pinned(home, tmp_path, monkeypatch):
    """``pinned(plugins)`` makes *plugins* the administrator's ``plugins`` section."""
    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))

    def pin(plugins):
        (managed / "config.yaml").write_text(json.dumps({"plugins": plugins}), encoding="utf-8")
        managed_scope.invalidate_managed_cache()

    yield pin
    managed_scope.invalidate_managed_cache()


@pytest.mark.parametrize("pin, verb, key, named", [
    ({"enabled": ["zzlisted"]}, "enable", "zzprobe", "enabled"),
    ({"enabled": ["zzlisted"], "disabled": []}, "enable", "zzprobe", "enabled"),
    ({"disabled": ["zzprobe"]}, "enable", "zzprobe", "disabled"),
    ({"enabled": ["zzprobe"], "disabled": ["zzprobe"]}, "enable", "zzprobe", "disabled"),
    ({"enabled": ["zzlisted"], "disabled": []}, "disable", "zzlisted", "disabled"),
])
def test_a_switch_the_administrator_pinned_is_refused(home, pinned, capsys, pin, verb, key, named):
    """The refusal names the list that decides, also while the plugin runs a profile elsewhere: ``--force``,
    which that refusal suggests, would not help."""
    for name in ("zzprobe", "zzlisted"):
        _write_plugin(home / "plugins", name, name)
    pinned(pin)
    mark_profile_run_elsewhere("work", key, root=home)
    refusal = f"Cannot change 'plugins.{named}': it is managed by your administrator"
    before = (home / "config.yaml").read_bytes()

    with pytest.raises(SystemExit) as exc:
        getattr(plugins_cmd, f"cmd_{verb}")(key)
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert refusal in " ".join((captured.out + captured.err).split())
    result = plugins_cmd.dashboard_set_agent_plugin_enabled(key, enabled=verb == "enable")
    assert result["ok"] is False and refusal in result["error"]
    on = {0} if verb == "enable" else set()
    with pytest.raises(plugins_cmd.PluginOperationError, match=refusal):
        _persist_plugin_selection([key], on, plugins_cmd._get_disabled_set(), {0} - on)
    assert (home / "config.yaml").read_bytes() == before


def test_a_pinned_enabled_list_leaves_the_switches_that_still_work(home, pinned):
    _write_plugin(home / "plugins", "zzlisted", "zzlisted")
    pinned({"enabled": ["zzlisted"]})
    # The disabled list is the user's own and wins at load; a bundled platform needs no enabled entry.
    for key in ("zzlisted", "platforms/simplex"):
        assert plugins_cmd.dashboard_set_agent_plugin_enabled(key, enabled=False)["ok"] is True
        assert key in _lists()[1]
        assert plugins_cmd._activate_key(key, enable=True) is True
        assert key not in _lists()[1]


def test_the_picker_judges_every_row_by_the_pinned_list_itself(home, pinned):
    # Enabling aa/zzflat drops its bare leaf from the list being saved, not from the administrator's.
    _write_plugin(home / "plugins", "aa/zzflat", "zznested")
    _write_plugin(home / "plugins", "zzflat", "zzflat")
    pinned({"disabled": ["zzflat"]})
    with pytest.raises(plugins_cmd.PluginOperationError, match="'zzflat' stays off"):
        _persist_plugin_selection(["aa/zzflat", "zzflat"], {0, 1}, plugins_cmd._get_disabled_set(), set())


def test_a_pinned_entry_for_a_project_sibling_does_not_name_the_nested_plugin(home, pinned, tmp_path, monkeypatch):
    project = tmp_path / "project"
    for rel in ("zzflat", "aa/zznested"):
        _write_plugin(project / ".hermes" / "plugins", rel, "zzflat")
    monkeypatch.chdir(project)
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    pinned({"enabled": ["zzflat"]})
    with pytest.raises(SystemExit):
        plugins_cmd.cmd_enable("aa/zznested")
