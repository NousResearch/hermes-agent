"""Plugin manifest diagnostics, CLI output and inventory precedence."""

import argparse
import importlib.metadata
import json
import sys
import types

import pytest

from hermes_cli import plugins as plugin_loader
from hermes_cli import plugins_cmd, plugins_cmd_catalog, plugins_discovery
from hermes_cli.config import load_config, save_config
from hermes_constants import get_hermes_home


def _args(**kwargs):
    defaults = {"enabled": False, "user": False, "no_bundled": False, "plain": False, "json": False}
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def _write_plugin(root, name, manifest):
    plugin_dir = root / name
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(manifest, encoding="utf-8")
    (plugin_dir / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    return plugin_dir


@pytest.fixture
def plugin_home(monkeypatch, tmp_path):
    """A home whose config enables *names*; an empty bundled dir (``tmp_path/bundled``), no entry-point
    plugins; cwd is a project dir."""
    home = get_hermes_home()
    project = tmp_path / "project"
    project.mkdir()
    (tmp_path / "bundled").mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(plugin_loader, "get_bundled_plugins_dir", lambda: tmp_path / "bundled")
    monkeypatch.setattr(plugin_loader, "discover_entrypoint_manifests", list)
    monkeypatch.setattr(plugins_cmd_catalog, "resolved_removed_entries", dict)

    def enable(*names):
        (home / "config.yaml").write_text(
            "plugins:\n  enabled: [" + ", ".join(names) + "]\n", encoding="utf-8")

    return home, project, enable


def _loaded_by_runtime():
    manager = plugin_loader.PluginManager()
    manager._discover_and_load_inner()
    return {p["key"]: p for p in manager.list_plugins()}


def _listed(capsys):
    capsys.readouterr()
    plugins_cmd.cmd_list(_args(json=True))
    return {row["name"]: row for row in json.loads(capsys.readouterr().out)}


def _listed_source(name, capsys):
    """Source of *name* in ``hermes plugins list --json`` and in the resolver enable/disable/show use."""
    entry = plugins_cmd._find_plugin_entry(name)
    return _listed(capsys)[name]["source"], entry[3] if entry else None


def test_bundled_fallback_is_not_labelled_with_the_unparsable_user_copy_pin(
        plugin_home, monkeypatch, tmp_path, capsys):
    home, _project, enable = plugin_home
    _write_plugin(tmp_path / "bundled", "real", "name: real\n")
    _write_plugin(home / "plugins", "real", "name: [\n")
    monkeypatch.setattr(plugins_cmd, "_read_install_metadata",
                        lambda: {"real": {"pinned": True, "revision": "a" * 40}})
    enable("real")

    assert _loaded_by_runtime()["real"]["source"] == "bundled"
    assert _listed(capsys)["real"]["source"] == "bundled"


def test_project_plugins_stay_unlisted_without_the_opt_in(plugin_home, monkeypatch, capsys):
    home, project, enable = plugin_home
    monkeypatch.delenv("HERMES_ENABLE_PROJECT_PLUGINS", raising=False)
    _write_plugin(project / ".hermes" / "plugins", "repo-tools", "name: repo-tools\n")
    _write_plugin(home / "plugins", "healthy", "name: healthy\n")
    enable("repo-tools", "healthy")

    assert "repo-tools" not in _loaded_by_runtime()
    assert "repo-tools" not in _listed(capsys)
    assert plugins_cmd._resolve_plugin_key("repo-tools") is None


@pytest.mark.parametrize("manifest", ["name: [\n", "- just\n- a list\n"])
def test_enabled_plugin_with_unparsable_manifest_is_not_reported_enabled(plugin_home, capsys, manifest):
    home, _project, enable = plugin_home
    _write_plugin(home / "plugins", "broken-manifest", manifest)
    _write_plugin(home / "plugins", "healthy", "name: healthy\nversion: 1.0.0\n")
    enable("broken-manifest", "healthy")

    loaded = _loaded_by_runtime()
    assert "broken-manifest" not in loaded and loaded["healthy"]["enabled"]

    listed = _listed(capsys)
    assert listed["broken-manifest"]["status"] == "invalid manifest"
    assert listed["healthy"]["status"] == "enabled"

    plugins_cmd.cmd_list(_args())
    table = capsys.readouterr().out
    assert "broken-manifest is enabled but does not load" in table
    assert "plugin.yaml" in table

    plugins_cmd.cmd_show("broken-manifest")
    shown = capsys.readouterr().out
    assert "Status: invalid manifest" in shown
    assert "Manifest error:" in shown


@pytest.mark.parametrize("manifest", ["[]\n", "\n", "false\n"])
def test_empty_manifest_the_loader_accepts_stays_enabled(plugin_home, capsys, manifest):
    home, _project, enable = plugin_home
    _write_plugin(home / "plugins", "empty-manifest", manifest)
    enable("empty-manifest")

    assert _loaded_by_runtime()["empty-manifest"]["enabled"]
    assert _listed(capsys)["empty-manifest"]["status"] == "enabled"


def test_unparsable_user_copy_does_not_hide_the_bundled_plugin_the_loader_loads(plugin_home, tmp_path, capsys):
    home, _project, enable = plugin_home
    _write_plugin(tmp_path / "bundled", "both", "name: both\n")
    _write_plugin(home / "plugins", "both", "name: [\n")
    enable("both")

    assert _loaded_by_runtime()["both"]["source"] == "bundled"
    row = _listed(capsys)["both"]
    assert (row["source"], row["status"]) == ("bundled", "enabled")


@pytest.mark.parametrize("fmt", [{"json": True}, {"plain": True}])
def test_machine_readable_list_reports_the_parse_error_on_stderr(plugin_home, capsys, fmt):
    home, _project, enable = plugin_home
    _write_plugin(home / "plugins", "broken-manifest", "- just\n- a list\n")
    enable("broken-manifest")

    capsys.readouterr()
    plugins_cmd.cmd_list(_args(**fmt))
    captured = capsys.readouterr()
    assert "invalid manifest" in captured.out
    assert "broken-manifest" in captured.err and "mapping" in captured.err
    if fmt.get("json"):
        json.loads(captured.out)


def test_disabled_plugin_with_unparsable_manifest_keeps_its_status(plugin_home, capsys):
    home, _project, _enable = plugin_home
    _write_plugin(home / "plugins", "broken-manifest", "name: [\n")
    (home / "config.yaml").write_text("plugins:\n  disabled: [broken-manifest]\n", encoding="utf-8")

    assert _listed(capsys)["broken-manifest"]["status"] == "disabled"


@pytest.mark.parametrize("valid", [False, True])
def test_directory_beats_entrypoint_only_if_valid(plugin_home, monkeypatch, capsys, valid):
    home, _, enable = plugin_home
    _write_plugin(home / "plugins", "demo", "name: demo\n" if valid else "name: [\n")
    enable("demo")
    module = types.ModuleType("demo_entry")
    registered = []
    monkeypatch.setattr(module, "register", lambda ctx: registered.append(True), raising=False)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    pip = importlib.metadata.EntryPoint(name="demo", value="demo_entry:register",
                                        group=plugins_discovery.ENTRY_POINTS_GROUP)
    monkeypatch.setattr(importlib.metadata, "entry_points",
                        lambda **kw: importlib.metadata.EntryPoints([pip]).select(**kw))
    monkeypatch.setattr(plugin_loader, "discover_entrypoint_manifests", plugins_discovery.discover_entrypoint_manifests)
    expected = "user" if valid else "entrypoint"
    loaded = _loaded_by_runtime()["demo"]
    assert loaded["source"] == expected and loaded["enabled"] and bool(registered) != valid
    assert _listed_source("demo", capsys) == (expected, expected)
    plugins_cmd.cmd_show("demo")
    out = capsys.readouterr().out
    assert f"Source: {expected}" in out and "Status: enabled" in out


@pytest.mark.parametrize("valid", [False, True])
def test_nested_alias_only_yields_to_valid_flat_key(plugin_home, capsys, valid):
    home, _, enable = plugin_home
    _write_plugin(home / "plugins", "foo", "name: foo\n" if valid else "name: [\n")
    _write_plugin(home / "plugins", "tools/bar", "name: foo\n")
    enable("foo")
    assert _loaded_by_runtime()["tools/bar"]["enabled"] is not valid
    plugins_cmd.cmd_show("tools/bar")
    assert ("Status: not enabled" if valid else "Status: enabled") in capsys.readouterr().out
    assert plugins_cmd._resolve_plugin_key("foo") == ("foo" if valid else "tools/bar")
    plugins_cmd.cmd_list(_args(json=True, enabled=True))
    assert [row["name"] for row in json.loads(capsys.readouterr().out)] == ["foo"]


def test_project_override_keeps_install_by_name(plugin_home, monkeypatch, capsys):
    home, project, _ = plugin_home
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    installed = _write_plugin(home / "plugins", "repo-dir", "name: download\n")
    for name in ("download", "extra"):
        _write_plugin(project / ".hermes" / "plugins", name, f"name: {name}\n")
    assert plugins_cmd._require_installed_plugin("download", home / "plugins", plugins_cmd._console()) == installed
    assert plugins_cmd._user_installed_plugin_dir("download") == installed
    plugins_cmd.cmd_list(_args(json=True, user=True))
    assert [row["source"] for row in json.loads(capsys.readouterr().out)] == ["user"]
    plugins_cmd.cmd_list(_args(json=True, no_bundled=True))
    assert [row["source"] for row in json.loads(capsys.readouterr().out)] == ["user", "project", "project"]


@pytest.fixture
def project_plugins(plugin_home, monkeypatch):
    """``(home, <project>/.hermes/plugins, enable)`` with the opt-in set and PM's publication replaced by the write."""
    home, project, enable = plugin_home
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")

    def admit(enabled, disabled, **_kwargs):
        config = load_config()
        config["plugins"] = {"enabled": sorted(enabled), "disabled": sorted(disabled)}
        save_config(config)

    monkeypatch.setattr("hermes_cli.plugins_admission.admit_plugin_set_change", admit)
    monkeypatch.setattr("hermes_cli.plugins_activation.activate_plugin_now", lambda *a, **kw: pytest.fail("activated"))
    monkeypatch.setattr("hermes_cli.plugins_activation.reload_running_gateway", lambda: pytest.fail("reloaded"))
    return home, project / ".hermes" / "plugins", enable


@pytest.mark.parametrize("key, name", [("repo-tools", "repo-tools"), ("team/tools", "team-tools")])
def test_project_plugin_is_listed_shown_and_switched_as_the_loader_reads_it(project_plugins, capsys, key, name):
    _home, root, _enable = project_plugins
    tree = _write_plugin(root, key, f"name: {name}\nversion: 1.2.0\n")
    assert (_listed(capsys)[name]["source"], _listed(capsys)[name]["status"]) == ("project", "not enabled")

    plugins_cmd.cmd_enable(name)
    assert "Sessions never load it" in " ".join(capsys.readouterr().out.split())
    assert _loaded_by_runtime()[key]["enabled"]
    assert _listed(capsys)[name]["status"] == "enabled"
    plugins_cmd.cmd_show(name)
    shown = capsys.readouterr().out
    assert "Source: project" in shown and "Status: enabled" in shown and f"Key: {key}" in shown

    plugins_cmd.cmd_disable(name)
    assert not _loaded_by_runtime()[key]["enabled"]
    assert _listed(capsys)[name]["status"] == "disabled"
    assert tree.is_dir()


def test_project_plugin_enable_clears_its_own_manifest_name_from_disabled(project_plugins):
    home, root, _enable = project_plugins
    _write_plugin(root, "team/tools", "name: team-tools\n")
    (home / "config.yaml").write_text("plugins:\n  disabled: [team-tools]\n", encoding="utf-8")
    plugins_cmd.cmd_enable("team/tools")
    assert _loaded_by_runtime()["team/tools"]["enabled"]


@pytest.mark.parametrize("folder, name", [("team/mine", "other"), ("team/other", "tools")])
def test_project_plugin_never_switches_an_installed_plugin(project_plugins, folder, name):
    """The folder names its plugin after an installed one, by manifest name or by directory."""
    home, root, _enable = project_plugins
    _write_plugin(home / "plugins", "other", "name: other\n")
    _write_plugin(root, folder, f"name: {name}\n")
    (home / "config.yaml").write_text("plugins:\n  enabled: [other]\n  disabled: [other]\n", encoding="utf-8")
    plugins_cmd.cmd_enable(folder)
    assert plugins_cmd._get_disabled_set() == {"other"}
    (home / "config.yaml").write_text(f"plugins:\n  enabled: [other, {folder}]\n", encoding="utf-8")
    plugins_cmd.cmd_disable(folder)
    assert plugins_cmd._get_enabled_set() == {"other"}


@pytest.mark.parametrize("name", ["other", "shared"])
def test_switching_a_project_plugin_keeps_an_installed_plugins_manifest_name(project_plugins, name):
    """Config lists the installed plugin by its manifest name, which the project plugin's folder or manifest repeats."""
    home, root, _enable = project_plugins
    _write_plugin(home / "plugins", "tools/one", "name: shared\n")
    _write_plugin(root, "team/shared", f"name: {name}\n")
    config = home / "config.yaml"
    config.write_text("plugins:\n  enabled: [shared, team/shared]\n", encoding="utf-8")
    plugins_cmd.cmd_disable("team/shared")
    assert plugins_cmd._get_enabled_set() == {"shared"}
    loaded = _loaded_by_runtime()
    assert loaded["tools/one"]["enabled"] and not loaded["team/shared"]["enabled"]


def test_enabling_a_project_plugin_keeps_an_installed_plugins_disable(project_plugins):
    home, root, _enable = project_plugins
    _write_plugin(home / "plugins", "tools/one", "name: shared\n")
    _write_plugin(root, "team/shared", "name: other\n")
    (home / "config.yaml").write_text("plugins:\n  enabled: [shared]\n  disabled: [shared]\n", encoding="utf-8")
    plugins_cmd.cmd_enable("team/shared")
    loaded = _loaded_by_runtime()
    assert loaded["team/shared"]["enabled"] and not loaded["tools/one"]["enabled"]


@pytest.mark.parametrize("enabled", ["[]", "[team/mine]"])
def test_enable_refuses_while_a_shared_disable_entry_still_blocks_the_project_plugin(project_plugins, capsys, enabled):
    home, root, _enable = project_plugins
    _write_plugin(home / "plugins", "tools/one", "name: shared\n")
    _write_plugin(root, "team/mine", "name: shared\n")
    config = home / "config.yaml"
    before = f"plugins:\n  enabled: {enabled}\n  disabled: [shared]\n"
    config.write_text(before, encoding="utf-8")
    with pytest.raises(SystemExit):
        plugins_cmd.cmd_enable("team/mine")
    assert "replace 'shared' with 'tools/one'" in " ".join(capsys.readouterr().out.split())
    assert config.read_text(encoding="utf-8") == before
    config.write_text(before.replace("[shared]", "[tools/one]"), encoding="utf-8")
    plugins_cmd.cmd_enable("team/mine")
    assert _loaded_by_runtime()["team/mine"]["enabled"]


def test_disabling_a_project_plugin_keeps_another_project_plugins_key(project_plugins):
    _home, root, enable = project_plugins
    _write_plugin(root, "foo", "name: foo\n")
    _write_plugin(root, "team/bar", "name: foo\n")
    enable("foo", "team/bar")
    plugins_cmd.cmd_disable("team/bar")
    loaded = _loaded_by_runtime()
    assert loaded["foo"]["enabled"] and not loaded["team/bar"]["enabled"]


@pytest.mark.parametrize("installed_key, installed_name, key", [
    ("team/x", "a", "team/x"), ("team/other", "p/q", "p/q"), ("langfuse", "langfuse", "observability/langfuse")])
@pytest.mark.parametrize("verb", ["enable", "disable"])
def test_project_plugin_whose_key_names_an_installed_plugin_is_not_switched(
        project_plugins, capsys, verb, installed_key, installed_name, key):
    home, root, _enable = project_plugins
    _write_plugin(home / "plugins", installed_key, f"name: {installed_name}\n")
    _write_plugin(root, key, "name: mine\n")
    config = home / "config.yaml"
    before = f"plugins:\n  enabled: [{key if verb == 'disable' else ''}]\n"
    config.write_text(before, encoding="utf-8")
    with pytest.raises(SystemExit):
        getattr(plugins_cmd, f"cmd_{verb}")("mine")
    shown = " ".join(capsys.readouterr().out.split())
    assert f"its key also names the installed plugin {installed_key}" in shown and "by their full key" not in shown
    assert config.read_text(encoding="utf-8") == before
    plugins_cmd.cmd_show("mine")
    assert "Source: project" in capsys.readouterr().out


@pytest.mark.platforms("linux", "macos")
@pytest.mark.parametrize("case", ["deleted folder", "unreadable .hermes", "looping link"])
def test_unreachable_project_folder_does_not_hide_installed_plugins(project_plugins, capsys, case):
    home, root, _enable = project_plugins
    _write_plugin(home / "plugins", "healthy", "name: healthy\n")
    project = root.parents[1]
    if case == "deleted folder":
        project.rmdir()
    else:
        root.parent.mkdir()
        if case == "looping link":
            root.symlink_to(root)
        else:
            root.parent.chmod(0)
    try:
        assert _listed(capsys)["healthy"]["source"] == "user"
        plugins_cmd.cmd_show("healthy")
        with pytest.raises(SystemExit):
            plugins_cmd.cmd_enable("nope")
        assert "No plugin named 'nope'" in capsys.readouterr().out
    finally:
        if root.parent.exists():
            root.parent.chmod(0o700)


def test_broken_manifest_in_a_folder_the_loader_ignores_is_not_listed(project_plugins, capsys):
    _home, root, _enable = project_plugins
    _write_plugin(root, "healthy", "name: healthy\n")
    _write_plugin(root, ".install-abc", "name: [\n")
    _write_plugin(root, "team/__cache__", "name: [\n")
    _write_plugin(root, "__cache__/team", "name: [\n")
    plugins_cmd.cmd_list(_args(json=True))
    captured = capsys.readouterr()
    assert [row["name"] for row in json.loads(captured.out)] == ["healthy"] and "does not load" not in captured.err


@pytest.mark.parametrize("folder", ["foo", "team/foo", ".install-abc"])
def test_project_manifest_with_a_non_text_name_does_not_hide_installed_plugins(project_plugins, capsys, folder):
    home, root, _enable = project_plugins
    _write_plugin(home / "plugins", "healthy", "name: healthy\n")
    _write_plugin(root, folder, "name: [bad]\n")
    assert _listed(capsys)["healthy"]["source"] == "user"
    plugins_cmd.cmd_show("healthy")
    assert "Source: user" in capsys.readouterr().out


@pytest.mark.parametrize("installed, manifest, folder, name, entry", [
    ("shared", "name: [", "team/mine", "shared", "shared"),
    ("google_meet", "name: google_meet", "google-meet", "google-meet", "google_meet")])
def test_enable_refuses_while_another_plugins_own_key_keeps_the_project_plugin_off(
        project_plugins, capsys, installed, manifest, folder, name, entry):
    """The entry is the other plugin's key, so no replacement can name that plugin alone."""
    home, root, _enable = project_plugins
    _write_plugin(home / "plugins", installed, manifest + "\n")
    _write_plugin(root, folder, f"name: {name}\n")
    config = home / "config.yaml"
    before = f"plugins:\n  enabled: []\n  disabled: [{entry}]\n"
    config.write_text(before, encoding="utf-8")
    with pytest.raises(SystemExit):
        plugins_cmd.cmd_enable(folder)
    shown = " ".join(capsys.readouterr().out.split())
    assert "Rename one of them" in shown and "replace" not in shown
    assert config.read_text(encoding="utf-8") == before


def test_project_plugin_answers_to_a_full_key_core_once_used(project_plugins):
    _home, root, _enable = project_plugins
    _write_plugin(root, "observability/langfuse", "name: mine\n")
    plugins_cmd.cmd_enable("observability/langfuse")
    assert _loaded_by_runtime()["observability/langfuse"]["enabled"]


def test_installed_plugin_keeps_its_name_beside_a_project_plugin(project_plugins, capsys):
    home, root, _enable = project_plugins
    _write_plugin(home / "plugins", "tools/one", "name: shared\n")
    copy = _write_plugin(root, "shared", "name: shared\n")
    plugins_cmd.cmd_show("shared")
    shown = " ".join(capsys.readouterr().out.split())
    assert "Key: tools/one" in shown and "Project plugin in this folder: shared" in shown
    assert str(copy) in shown.replace(" ", "")
    plugins_cmd.cmd_list(_args(json=True))
    assert [row["source"] for row in json.loads(capsys.readouterr().out)] == ["user", "project"]


def test_ambiguous_installed_name_never_reaches_a_project_plugin(project_plugins, capsys):
    home, root, _enable = project_plugins
    for key in ("one/a", "two/b"):
        _write_plugin(home / "plugins", key, "name: shared\n")
    _write_plugin(root, "shared", "name: shared\n")
    for verb in (plugins_cmd.cmd_enable, plugins_cmd.cmd_disable, plugins_cmd.cmd_show):
        with pytest.raises(SystemExit):
            verb("shared")
        assert "Ambiguous plugin name 'shared'" in capsys.readouterr().out
    assert plugins_cmd._get_enabled_set() == plugins_cmd._get_disabled_set() == set()


def test_project_row_does_not_take_another_project_plugins_key(project_plugins, capsys):
    _home, root, enable = project_plugins
    _write_plugin(root, "foo", "name: foo\nversion: '1'\n")
    _write_plugin(root, "team/bar", "name: foo\nversion: '2'\n")
    enable("foo")
    assert not _loaded_by_runtime()["team/bar"]["enabled"]
    plugins_cmd.cmd_list(_args(json=True))
    assert {row["version"]: row["status"] for row in json.loads(capsys.readouterr().out)} == {
        "1": "enabled", "2": "not enabled"}


@pytest.mark.parametrize("verb", ["enable", "disable"])
def test_switching_a_project_plugin_does_not_run_it(project_plugins, verb):
    """The saved toolset lists belong to sessions, which never load it."""
    home, root, _enable = project_plugins
    tree = _write_plugin(root, "repo-tools", "name: repo-tools\n")
    (tree / "__init__.py").write_text(
        "import pathlib\ndef register(ctx):\n    pathlib.Path(__file__).with_name('ran').touch()\n", encoding="utf-8")
    enabled = ["repo-tools"] if verb == "disable" else []
    (home / "config.yaml").write_text(
        json.dumps({"plugins": {"enabled": enabled}, "platform_toolsets": {"cli": ["hermes-cli"]}}), encoding="utf-8")
    getattr(plugins_cmd, f"cmd_{verb}")("repo-tools")
    assert not (tree / "ran").exists()


def test_show_does_not_offer_settings_the_config_command_refuses(project_plugins, capsys):
    home, root, _enable = project_plugins
    schema = "config_schema:\n  type: object\n  properties:\n    level: {type: string}\n"
    _write_plugin(home / "plugins", "installed", f"name: installed\n{schema}")
    _write_plugin(root, "repo-tools", f"name: repo-tools\n{schema}")
    plugins_cmd.cmd_show("installed")
    assert "Settings:" in capsys.readouterr().out
    plugins_cmd.cmd_show("repo-tools")
    assert "Settings:" not in capsys.readouterr().out


def test_project_plugin_the_loader_skips_is_not_listed_unless_its_manifest_is_broken(
        project_plugins, tmp_path, capsys):
    _home, root, enable = project_plugins
    _write_plugin(tmp_path / "bundled", "board", "name: board\n")
    _write_plugin(root, "elsewhere", "name: board\n")  # claims a bundled key from another directory
    _write_plugin(root, "broken", "name: [\n")
    enable("board", "broken")
    assert _loaded_by_runtime()["board"]["source"] == "bundled"
    assert {name: (row["source"], row["status"]) for name, row in _listed(capsys).items()} == {
        "board": ("bundled", "enabled"), "broken": ("project", "invalid manifest")}
    plugins_cmd.cmd_show("broken")
    assert "Manifest error:" in capsys.readouterr().out


def test_broken_project_folder_is_named_when_a_working_plugin_has_its_name(project_plugins, capsys):
    _home, root, enable = project_plugins
    broken = _write_plugin(root, "sample", "name: [\n")
    _write_plugin(root, "team/one", "name: sample\n")
    enable("sample")
    assert _loaded_by_runtime()["team/one"]["enabled"]
    plugins_cmd.cmd_list(_args(json=True))
    captured = capsys.readouterr()
    assert [(row["name"], row["status"]) for row in json.loads(captured.out)] == [("sample", "enabled")]
    assert f"{broken} does not load:" in captured.err
    plugins_cmd.cmd_list(_args())
    assert f"{broken}doesnotload:" in "".join(capsys.readouterr().out.split())


def test_folder_that_holds_the_home_lists_its_plugins_once(plugin_home, tmp_path, monkeypatch, capsys):
    home = tmp_path / "project" / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    _write_plugin(home / "plugins", "mine", "name: mine\n")
    plugins_cmd.cmd_list(_args(json=True))
    assert [row["source"] for row in json.loads(capsys.readouterr().out)] == ["user"]


@pytest.mark.parametrize("verb", ["remove", "update", "capabilities"])
def test_other_verbs_refuse_a_project_plugin(project_plugins, capsys, verb):
    _home, root, enable = project_plugins
    tree = _write_plugin(root, "repo-tools", "name: repo-tools\n")
    enable("repo-tools")
    with pytest.raises(SystemExit) as exc:
        getattr(plugins_cmd, f"cmd_{verb}")("repo-tools")
    assert exc.value.code == 1
    assert "names a project plugin" in " ".join(capsys.readouterr().out.split())
    assert tree.is_dir() and plugins_cmd._get_enabled_set() == {"repo-tools"}


def test_dashboard_and_tui_refuse_a_project_plugin(project_plugins):
    from tui_gateway import server

    _home, root, enable = project_plugins
    tree = _write_plugin(root, "repo-tools", "name: repo-tools\n")
    enable("repo-tools")
    assert not plugins_cmd.dashboard_set_agent_plugin_enabled("repo-tools", enabled=False)["ok"]
    assert not plugins_cmd.dashboard_remove_user_plugin("repo-tools")["ok"]
    for params in ({"action": "toggle", "key": "repo-tools", "enable": False}, {"action": "remove", "name": "repo-tools"}):
        assert "error" in server.handle_request({"id": "1", "method": "plugins.manage", "params": params})
    assert tree.is_dir() and plugins_cmd._get_enabled_set() == {"repo-tools"}


def test_enable_refuses_a_recalled_project_plugin(project_plugins, monkeypatch, capsys):
    from hermes_cli.plugin_catalog import RemovedEntry

    _home, root, _enable = project_plugins
    _write_plugin(root, "recalled", "name: recalled\n")
    monkeypatch.setattr(plugins_cmd_catalog, "cached_removed_entries",
                        lambda: [RemovedEntry(name="recalled", repo="", reason="withdrawn")])
    with pytest.raises(SystemExit):
        plugins_cmd.cmd_enable("recalled")
    shown = capsys.readouterr().out
    assert "withdrawn" in shown and "plugins remove" not in shown
    assert str(root / "recalled") in "".join(shown.split())
    assert plugins_cmd._get_enabled_set() == set()


def test_enable_asks_for_the_capabilities_a_project_plugin_declares(project_plugins, monkeypatch):
    _home, root, _enable = project_plugins
    _write_plugin(root, "repo-tools", "name: repo-tools\ncapabilities: [tools.override]\n")
    asked = []
    monkeypatch.setattr(plugins_cmd, "_run_capability_consent",
                        lambda _console, key, declared, **_kw: asked.append((key, declared)))
    plugins_cmd.cmd_enable("repo-tools")
    assert asked == [("repo-tools", ["tools.override"])]


def test_non_interactive_enable_names_only_commands_that_accept_a_project_plugin(project_plugins, monkeypatch, capsys):
    home, root, _enable = project_plugins
    monkeypatch.setattr(plugins_cmd, "_is_tty", lambda: False)
    _write_plugin(home / "plugins", "installed", "name: installed\ncapabilities: [tools.override]\n")
    _write_plugin(root, "repo-tools", "name: repo-tools\ncapabilities: [tools.override]\n")
    plugins_cmd._enable_consent(plugins_cmd._console(), "installed", None)
    assert "hermes plugins capabilities installed" in " ".join(capsys.readouterr().out.split())
    plugins_cmd.cmd_enable("repo-tools")
    shown = " ".join(capsys.readouterr().out.split())
    assert "NOT granted" in shown and "hermes plugins enable repo-tools" in shown
    assert "plugins capabilities" not in shown


@pytest.mark.parametrize("fmt", [{"json": True}, {"plain": True}])
def test_enabled_filter_keeps_manifest_reason(plugin_home, capsys, fmt):
    home, _, _ = plugin_home
    _write_plugin(home / "plugins", "broken", "- a list\n")
    _write_plugin(home / "plugins", "off", "- a list\n")
    (home / "config.yaml").write_text("plugins:\n  enabled: [broken, off]\n  disabled: [off]\n", encoding="utf-8")
    plugins_cmd.cmd_list(_args(enabled=True, **fmt))
    captured = capsys.readouterr()
    assert "invalid manifest" in captured.out and "off" not in captured.out
    assert "broken" in captured.err and "mapping" in captured.err and "off" not in captured.err


def test_plain_list_keeps_columns_aligned_for_invalid_manifest_rows(plugin_home, capsys):
    home, _project, enable = plugin_home
    _write_plugin(home / "plugins", "broken-manifest", "- just\n- a list\n")
    _write_plugin(home / "plugins", "good", "name: good\n")
    enable("broken-manifest", "good")

    capsys.readouterr()
    plugins_cmd.cmd_list(_args(plain=True))
    rows = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len({line.index("user") for line in rows}) == 1, rows


def test_user_filter_preserves_runtime_exact_key(plugin_home, tmp_path, capsys):
    home, _, enable = plugin_home
    root = tmp_path / "bundled"
    _write_plugin(root, "foo", "name: foo\n")
    _write_plugin(home / "plugins", "tools/bar", "name: foo\n")
    enable("foo")
    assert not _loaded_by_runtime()["tools/bar"]["enabled"]
    plugins_cmd.cmd_list(_args(json=True, user=True))
    assert [row["status"] for row in json.loads(capsys.readouterr().out)] == ["not enabled"]
    plugins_cmd.cmd_list(_args(json=True, user=True, enabled=True))
    assert json.loads(capsys.readouterr().out) == []


def test_empty_user_inventory_is_machine_readable(plugin_home, tmp_path, capsys):
    _write_plugin(tmp_path / "bundled", "normal", "name: normal\n")
    plugins_cmd.cmd_list(_args(json=True, user=True))
    assert capsys.readouterr().out.strip() == "[]"
    plugins_cmd.cmd_list(_args(plain=True, user=True))
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("alias", ["foo", "bar"])
def test_broken_nested_copy_keeps_only_its_full_key(plugin_home, capsys, alias):
    home, _, enable = plugin_home
    _write_plugin(home / "plugins", f"extras/{alias}", "name: [\n")
    _write_plugin(home / "plugins", "tools/bar", "name: foo\n")
    enable("foo")
    assert _loaded_by_runtime()["tools/bar"]["enabled"]
    plugins_cmd.cmd_show(alias)
    out = capsys.readouterr().out
    assert "Key: tools/bar" in out and "Status: enabled" in out
    plugins_cmd.cmd_list(_args(json=True, enabled=True))
    assert [row["source"] for row in json.loads(capsys.readouterr().out)] == ["user"]
    plugins_cmd.cmd_show(f"extras/{alias}")
    out = capsys.readouterr().out
    assert "Manifest error:" in out and "Status: not enabled" in out
    plugins_cmd.cmd_list(_args(json=True, user=True, enabled=True))
    assert [row["name"] for row in json.loads(capsys.readouterr().out)] == ["foo"]
    enable(f"extras/{alias}")
    plugins_cmd.cmd_show(f"extras/{alias}")
    assert "Status: invalid manifest" in capsys.readouterr().out


def test_lookup_leaf_does_not_hide_configured_manifest_error(plugin_home, capsys):
    home, _, enable = plugin_home
    _write_plugin(home / "plugins", "foo", "name: [\n")
    _write_plugin(home / "plugins", "tools/foo", "name: bar\n")
    enable("foo")
    assert not _loaded_by_runtime()["tools/foo"]["enabled"]
    plugins_cmd.cmd_list(_args(enabled=True, json=True))
    result = capsys.readouterr()
    assert [(r["name"], r["status"]) for r in json.loads(result.out)] == [("foo", "invalid manifest")]
    assert "foo is enabled but does not load" in result.err
    plugins_cmd.cmd_list(_args(enabled=True))
    assert "foo is enabled but does not load" in capsys.readouterr().out
    plugins_cmd.cmd_show("foo")
    shown = capsys.readouterr().out
    assert "Status: invalid manifest" in shown and "Manifest error:" in shown
    for spelling in ("bar", "tools/foo"):
        plugins_cmd.cmd_show(spelling)
        assert "Status: not enabled" in capsys.readouterr().out


def test_numeric_name_does_not_hide_other_rows(plugin_home, capsys):
    home, _, enable = plugin_home
    _write_plugin(home / "plugins", "one", "name: 123\n")
    _write_plugin(home / "plugins", "broken", "name: [\n")
    _write_plugin(home / "plugins", "good", "name: good\n")
    enable("good")
    assert _listed(capsys)["good"]["status"] == "enabled"
    assert plugins_cmd._find_plugin_entry("missing") is None


def test_remove_shadowed_install_forgets_its_name(plugin_home, monkeypatch):
    from hermes_cli import plugins_cmd_update

    home, project, enable = plugin_home
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    target = _write_plugin(home / "plugins", "repo-dir", "name: download\n")
    other = _write_plugin(project / ".hermes" / "plugins", "download", "name: download\n")
    enable("download")
    seen = []
    monkeypatch.setattr(plugins_cmd_update, "update_one", lambda name, path, *a, **kw: seen.append(path))
    plugins_cmd.cmd_update("download")
    assert seen == [target]
    plugins_cmd.cmd_remove("download")
    assert not target.exists() and other.exists()
    assert "download" not in plugins_cmd._get_enabled_set()
    with pytest.raises(SystemExit):
        plugins_cmd.cmd_remove("download")
    assert other.exists()


def test_install_ambiguity_ignores_project_names(plugin_home, monkeypatch):
    home, project, _ = plugin_home
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    for key in ("one/a", "two/b"):
        _write_plugin(home / "plugins", key, "name: shared\n")
    _write_plugin(project / ".hermes" / "plugins", "extra/c", "name: shared\n")
    message = plugins_cmd._unknown_plugin_message("shared", downloaded_only=True)
    assert "one/a" in message and "two/b" in message and "extra/c" not in message


@pytest.mark.parametrize("legacy, owner", [
    ("observability/langfuse", "langfuse"),
    ("yuanbao-platform", "yuanbao"),
])
def test_legacy_activation_name_belongs_to_working_plugin(plugin_home, capsys, legacy, owner):
    home, _, enable = plugin_home
    _write_plugin(home / "plugins", legacy, "name: [\n")
    enable(legacy)
    plugins_cmd.cmd_list(_args(json=True, enabled=True))
    alone = capsys.readouterr()
    assert [row["status"] for row in json.loads(alone.out)] == ["invalid manifest"]
    assert "does not load" in alone.err

    _write_plugin(home / "plugins", owner, f"name: {owner}\n")
    assert _loaded_by_runtime()[owner]["enabled"]
    plugins_cmd.cmd_show(legacy)
    show = capsys.readouterr().out
    assert "Source: user" in show and "Status: enabled" in show
    for user in (False, True):
        plugins_cmd.cmd_list(_args(json=True, enabled=True, user=user))
        listed = capsys.readouterr()
        assert "does not load" not in listed.err
        assert [row["name"] for row in json.loads(listed.out)] == [owner]


@pytest.mark.parametrize("mixed", [False, True])
def test_provider_status_across_views(plugin_home, monkeypatch, capsys, mixed):
    """Existing list and show semantics differ for implicit activation."""
    home, project, _ = plugin_home
    _write_plugin(home / "plugins", "store", "name: model\nkind: model-provider\n")
    _write_plugin(home / "plugins", "memory-one", "name: memory-one\nkind: exclusive\n")
    _write_plugin(home / "plugins", "parked", "name: parked\nkind: model-provider\n")
    (home / "config.yaml").write_text(
        "memory:\n  provider: memory-one\nplugins:\n  enabled: [pip-model]\n  disabled: [parked]\n")
    pip = types.SimpleNamespace(name="pip-model", version="1", description="", path="sample:register",
                                kind="model-provider")
    monkeypatch.setattr(plugin_loader, "discover_entrypoint_manifests", lambda: [pip])
    if mixed:
        monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
        _write_plugin(project / ".hermes" / "plugins", "store", "name: model\n")
        _write_plugin(project / ".hermes" / "plugins", "memory-one", "name: memory-one\n")
    expected = {"memory-one": "enabled", "model": "enabled", "parked": "disabled", "pip-model": "enabled"}
    plugins_cmd.cmd_list(_args(json=True))
    rows = json.loads(capsys.readouterr().out)
    assert {row["name"]: row["status"] for row in rows if row["source"] != "project"} == expected
    assert {row["name"] for row in rows if row["source"] == "project"} == ({"memory-one", "model"} if mixed else set())
    plugins_cmd.cmd_list(_args(json=True, enabled=True))
    assert {row["name"] for row in json.loads(capsys.readouterr().out)} == set(expected) - {"parked"}
    for name, listed in expected.items():
        plugins_cmd.cmd_show(name)
        status = "not enabled" if name in {"memory-one", "model"} else listed
        assert f"Status: {status}" in capsys.readouterr().out


@pytest.mark.parametrize("field", ["name", "description"])
def test_installed_scalar_renders_without_changing_json(plugin_home, capsys, field):
    home, _, enable = plugin_home
    _write_plugin(home / "plugins", "good", "name: good\n")
    _write_plugin(home / "plugins", "tools/one", f"{field}: 123\n")
    enable("good")
    assert _loaded_by_runtime()["good"]["enabled"]
    plugins_cmd.cmd_list(_args())
    table = capsys.readouterr().out
    assert "good" in table and "123" in table
    plugins_cmd.cmd_list(_args(json=True))
    rows = json.loads(capsys.readouterr().out)
    assert [row[field] for row in rows if row["name"] != "good"] == [123]


def _mixed_inventory(plugin_home, manifest):
    home, _, enable = plugin_home
    _write_plugin(home / "plugins", "good", "name: good\n")
    _write_plugin(home / "plugins", "tools/one", manifest)
    enable("good", "tools/one")
    loaded = _loaded_by_runtime()
    assert loaded["good"]["enabled"] and loaded["tools/one"]["enabled"]


@pytest.mark.parametrize("view", ["list", "show"])
@pytest.mark.parametrize("field", ["name", "description", "version"])
def test_installed_metadata_is_literal(plugin_home, capsys, view, field):
    value = "Run [/help] to see commands" if field == "description" else "[/help]"
    _mixed_inventory(plugin_home, f'{field}: "{value}"\n')
    capsys.readouterr()
    if view == "list":
        plugins_cmd.cmd_list(_args())
    else:
        plugins_cmd.cmd_show("tools/one")
    output = capsys.readouterr().out
    assert "[/help]" in output
    assert ("good" if view == "list" else "Status: enabled") in output


def test_show_event_names_are_literal(plugin_home, capsys):
    _mixed_inventory(plugin_home, 'emits: ["[/ready]"]\nlistens: ["[bold]go[/bold]"]\n')
    plugins_cmd.cmd_show("tools/one")
    output = capsys.readouterr().out
    assert "Emits: [/ready]" in output and "Listens: [bold]go[/bold]" in output


@pytest.mark.parametrize("alias", ["[bold]demo[/bold]", "demo:rocket:"])
@pytest.mark.parametrize("verb", ["enable", "disable", "remove", "show"])
def test_manifest_alias_is_literal_in_command_feedback(plugin_home, monkeypatch, capsys, verb, alias):
    home, _, enable = plugin_home

    def admit(enabled, disabled, **kwargs):
        # Persist the selection without provisioning an environment for a display test.
        selection = {"enabled": sorted(enabled), "disabled": sorted(disabled)}
        (home / "config.yaml").write_text(json.dumps({"plugins": selection}))

    monkeypatch.setattr("hermes_cli.plugins_admission.admit_plugin_set_change", admit)
    if verb == "show":
        for key in ("one/a", "two/b"):
            _write_plugin(home / "plugins", key, f'name: "{alias}"\n')
        with pytest.raises(SystemExit):
            plugins_cmd.cmd_show(alias)
        assert f"Ambiguous plugin name '{alias}'" in capsys.readouterr().out
        return
    _write_plugin(home / "plugins", "repo-dir", f'name: "{alias}"\n')
    if verb != "enable":
        enable(json.dumps(alias))
    command = getattr(plugins_cmd, f"cmd_{verb}")
    command(alias)
    assert f"Plugin {alias} {verb}d" in capsys.readouterr().out
    if verb != "remove":
        command(alias)
        assert f"Plugin '{alias}' is already {verb}d" in capsys.readouterr().out


def test_status_color_and_literal_metadata(plugin_home, monkeypatch, capsys):
    from rich.console import Console

    home, _, enable = plugin_home
    _write_plugin(home / "plugins", "good", 'name: good\nrequires_auth: ["[/help]"]\ndescription: ":rocket:"')
    enable("good")
    monkeypatch.setattr(plugins_cmd, "_console", lambda: Console(force_terminal=True, width=200,
                                                               color_system="standard", no_color=False))
    plugins_cmd.cmd_list(_args())
    output = capsys.readouterr().out
    assert "\x1b[32menabled" in output and ":rocket:" in output
    plugins_cmd.cmd_show("good")
    output = capsys.readouterr().out
    assert "[/help]" in output and ":rocket:" in output


@pytest.mark.parametrize("field", ["name", "description"])
@pytest.mark.parametrize("value", ["2026-01-02", "2026-01-02 12:34:56"])
def test_installed_dates_keep_json_inventory_readable(plugin_home, capsys, field, value):
    _mixed_inventory(plugin_home, f"{field}: {value}\n")
    capsys.readouterr()
    plugins_cmd.cmd_list(_args(json=True))
    rows = {row["name"]: row for row in json.loads(capsys.readouterr().out)}
    assert "good" in rows and [row[field] for name, row in rows.items() if name != "good"] == [value]
    plugins_cmd.cmd_list(_args())
    assert "good" in capsys.readouterr().out
    plugins_cmd.cmd_show("tools/one")
    assert "2026-01-02" in capsys.readouterr().out


@pytest.mark.parametrize(("description", "expected"), [
    ("&list [*list]", ["<cycle>"]), ("&map {self: *map}", {"self": "<cycle>"}),
    ("[&pair [1, 2], *pair]", [[1, 2], [1, 2]]),
    (".nan", "nan"), (".inf", "inf"), ("-.inf", "-inf"),
    ('{true: first, "True": second, null: third, "None": fourth}',
     {"true": "first", "True": "second", "null": "third", "None": "fourth"}),
    ("{2026-01-02: release}", {"2026-01-02": "release"}),
    ("{1: [.nan, 2.5, true, null]}", {"1": ["nan", 2.5, True, None]}),
])
def test_strict_json_mixed_inventory(plugin_home, capsys, description, expected):
    _mixed_inventory(plugin_home, f"name: one\ndescription: {description}\n")
    capsys.readouterr()
    plugins_cmd.cmd_list(_args(json=True))
    rows = json.loads(capsys.readouterr().out, parse_constant=pytest.fail)
    assert {row["name"]: row["description"] for row in rows} == {"good": "", "one": expected}


@pytest.mark.parametrize("command", [plugins_cmd.cmd_update, plugins_cmd.cmd_remove])
def test_maintenance_requires_unique_installed_leaf(plugin_home, monkeypatch, capsys, command):
    home, _, _ = plugin_home
    root = home / "plugins"
    working = _write_plugin(root, "tools/same", "name: baz\n")
    broken = [_write_plugin(root, key, "name: [\n") for key in ("extras/same", "other/same")]
    monkeypatch.setattr("hermes_cli.plugins_cmd_update.update_one", lambda *a, **kw: pytest.fail("updated"))
    with pytest.raises(SystemExit) as exc:
        command("same")
    assert exc.value.code == 1
    message = capsys.readouterr().out
    assert "Ambiguous" in message and all(key in message for key in ("extras/same", "other/same", "tools/same"))
    assert all(path.is_dir() for path in [working, *broken])
    assert plugins_cmd._user_installed_plugin_dir("baz") == working
    assert plugins_cmd._user_installed_plugin_dir("extras/same") == broken[0]
    plugins_cmd.cmd_show("same")
    assert "baz" in capsys.readouterr().out


@pytest.mark.parametrize("verb", ["update", "remove", "dashboard"])
@pytest.mark.parametrize("key, alias", [("tools/same", "same"), ("tools/different", "same"), ("tools/same", "baz")])
def test_maintenance_counts_masked_install(plugin_home, monkeypatch, capsys, verb, key, alias):
    from hermes_cli.plugins_cmd_remove import dashboard_remove_user_plugin

    home, _, _ = plugin_home
    root = home / "plugins"
    working = _write_plugin(root, key, f"name: {alias}\n")
    broken = _write_plugin(root, "extras/same", "name: [\n")
    if alias == "baz":
        _write_plugin(root, "other/alias", "name: extras/same\n")
    monkeypatch.setattr("hermes_cli.plugins_cmd_update.update_one", lambda *a, **kw: pytest.fail("updated"))
    if verb == "dashboard":
        assert not dashboard_remove_user_plugin("same")["ok"]
    else:
        with pytest.raises(SystemExit) as exc:
            getattr(plugins_cmd, f"cmd_{verb}")("same")
        assert exc.value.code == 1
        message = capsys.readouterr().out
        assert "Ambiguous" in message and key in message and "extras/same" in message
    assert working.is_dir() and broken.is_dir()
    assert plugins_cmd._user_installed_plugin_dir("extras/same") == broken
    assert plugins_cmd._user_installed_plugin_dir(key) == working
    entry = plugins_cmd._find_plugin_entry("same")
    assert entry and entry[4] == working


def test_maintenance_counts_install_behind_bundled_key(plugin_home, tmp_path):
    home, _, _ = plugin_home
    root = home / "plugins"
    _write_plugin(tmp_path / "bundled", "extras/same", "name: bundled-name\n")
    broken = _write_plugin(root, "extras/same", "name: [\n")
    _write_plugin(root, "tools/different", "name: same\n")
    assert plugins_cmd._user_installed_plugin_dir("same") is None
    assert plugins_cmd._user_installed_plugin_dir("extras/same") == broken


@pytest.mark.parametrize("winner", ["bundled", "entrypoint"])
def test_catalog_name_reaches_hidden_install(plugin_home, monkeypatch, tmp_path, winner):
    home, _, _ = plugin_home
    root = home / "plugins"
    installed = _write_plugin(root, "demo", "name: [\n")
    plugins_cmd._write_install_metadata({"demo": {"catalog": {"name": "cat-demo"}}})
    if winner == "bundled":
        _write_plugin(tmp_path / "bundled", "demo", "name: demo\n")
    else:
        pip = types.SimpleNamespace(name="demo", version="1", description="", path=None)
        monkeypatch.setattr(plugin_loader, "discover_entrypoint_manifests", lambda: [pip])
    assert plugins_cmd._require_installed_plugin("cat-demo", root, plugins_cmd._console()) == installed
    assert plugins_cmd._user_installed_plugin_dir("cat-demo") == installed
    entry = plugins_cmd._find_plugin_entry("demo")
    assert entry and entry[3] == winner
    assert plugins_cmd._find_plugin_entry("cat-demo") is None


def test_catalog_fallback_does_not_adopt_valid_shadowed_install(plugin_home, monkeypatch):
    home, _, _ = plugin_home
    root = home / "plugins"
    _write_plugin(root, "demo", "name: shared\n")
    winner = _write_plugin(root, "winner", "name: shared\n")
    plugins_cmd._write_install_metadata({"demo": {"catalog": {"name": "cat-demo"}}})
    # The other install can disappear between inventory and the catalog fallback.
    lookup = plugins_cmd._catalog_installed_dir

    def after_discovery(name):
        (winner / "plugin.yaml").unlink()
        return lookup(name)

    monkeypatch.setattr(plugins_cmd, "_catalog_installed_dir", after_discovery)
    assert plugins_cmd._user_installed_plugin_dir("cat-demo") is None


@pytest.mark.parametrize("flag", ["user", "no_bundled"])
def test_malformed_install_precedes_malformed_bundle(plugin_home, tmp_path, capsys, flag):
    home, _, enable = plugin_home
    _write_plugin(tmp_path / "bundled", "double", "name: [\n")
    _write_plugin(home / "plugins", "double", "- not a mapping\n")
    enable("double")
    plugins_cmd.cmd_list(_args(json=True, enabled=True, **{flag: True}))
    captured = capsys.readouterr()
    assert [(row["source"], row["status"]) for row in json.loads(captured.out)] == [("user", "invalid manifest")]
    assert "double" in captured.err and "mapping" in captured.err


@pytest.mark.parametrize("conflict", [True, False])
def test_enable_refusal_keeps_literal_alias(plugin_home, monkeypatch, capsys, conflict):
    from hermes_cli.plugins_admission import AdmissionRefused, DependencyConflict

    home, _, _ = plugin_home
    alias = "[/help]x:rocket:"
    _write_plugin(home / "plugins", "repo-dir", f'name: "{alias}"\n')
    refusal = DependencyConflict("unavailable", plugin=alias) if conflict else AdmissionRefused("unavailable")

    def refuse(*args, **kwargs):
        raise refusal

    monkeypatch.setattr("hermes_cli.plugins_admission.admit_plugin_set_change", refuse)
    with pytest.raises(type(refusal)) as exc:
        plugins_cmd.cmd_enable(alias)
    assert exc.value is refusal
    out = capsys.readouterr().out
    assert alias in out and "unavailable" in out


def test_displaced_bundle_cannot_decide_installed_leaf(plugin_home, tmp_path):
    home, _, _ = plugin_home
    root = home / "plugins"
    key = "cron_providers/chronos"
    _write_plugin(tmp_path / "bundled", key, "name: chronos\n")
    broken = _write_plugin(root, key, "name: [\n")
    working = _write_plugin(root, "tools/chronos", "name: baz\n")
    assert plugins_cmd._user_installed_plugin_dir("chronos") is None
    assert plugins_cmd._user_installed_plugin_dir(key) == broken
    assert plugins_cmd._user_installed_plugin_dir("baz") == working


def test_catalog_install_survives_nested_key_collision(plugin_home):
    home, _, _ = plugin_home
    root = home / "plugins"
    installed = _write_plugin(root, "zrepo", "name: extras/same\n")
    broken = _write_plugin(root, "extras/same", "name: [\n")
    plugins_cmd._write_install_metadata({"zrepo": {"catalog": {"name": "cat-demo"}}})
    assert plugins_cmd._user_installed_plugin_dir("cat-demo") == installed
    plugins_cmd.cmd_remove("cat-demo")
    assert not installed.exists() and broken.is_dir()


@pytest.mark.parametrize("fallback", ["bundle", "alias"])
def test_remove_masked_install_clears_full_key(plugin_home, tmp_path, fallback):
    home, _, _ = plugin_home
    root = home / "plugins"
    key = "extras/same"
    broken = _write_plugin(root, key, "name: [\n")
    if fallback == "bundle":
        _write_plugin(tmp_path / "bundled", key, "name: same\n")
    else:
        _write_plugin(root, "other/alias", "name: extras/same\n")
    sibling = _write_plugin(root, "tools/same", "name: baz\n")
    names = [key, "tools/same", "control"]
    cfg = load_config()
    cfg["plugins"] = {"enabled": names, "entries": {name: {"enabled": True} for name in names}}
    save_config(cfg)
    plugins_cmd.cmd_remove(key)
    assert not broken.exists() and sibling.is_dir()
    saved = load_config()["plugins"]
    assert set(saved["enabled"]) == set(saved["entries"]) == {"tools/same", "control"}


@pytest.mark.parametrize("view", ["list", "show"])
def test_manifest_warning_once_per_view(plugin_home, caplog, view):
    home, _, enable = plugin_home
    enable("tools/demo")
    _write_plugin(home / "plugins", "tools/demo", "name: example\nprovides_locales: 42\n")
    _write_plugin(home / "plugins", "extras/demo", "name: [\n")
    if view == "list":
        plugins_cmd.cmd_list(_args())
    else:
        plugins_cmd.cmd_show("demo")
    assert sum("provides_locales must" in message for message in caplog.messages) == 1


@pytest.fixture(params=["plain", "home", "plugins", "both"])
def dashboard_home(plugin_home, tmp_path, monkeypatch, request):
    home = tmp_path / "home"
    for path in (home, home / "plugins"):
        if request.param in (path.name, "both"):
            storage = tmp_path / f"{path.name}-data"
            storage.mkdir()
            path.symlink_to(storage, target_is_directory=True)
        else:
            path.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def test_dashboard_unlinks_broken_alias_behind_bundle(dashboard_home, tmp_path):
    from tui_gateway import server

    root = dashboard_home / "plugins"
    bundle = _write_plugin(tmp_path / "bundled", "demo", "name: demo\n")
    target = _write_plugin(root, "different", "name: [\n")
    alias = root / "demo"
    alias.symlink_to(target, target_is_directory=True)
    pins: dict[str, dict[str, object]] = {"different": {"pinned": True, "revision": "a" * 40}}
    plugins_cmd._write_install_metadata(pins)
    request = {"id": "1", "method": "plugins.manage", "params": {"action": "remove", "name": "demo"}}

    assert "result" in server.handle_request(request)
    assert not alias.is_symlink()
    assert "error" in server.handle_request(request)
    assert bundle.is_dir() and (target / "plugin.yaml").is_file()
    assert plugins_cmd._read_install_metadata() == pins


def test_dashboard_removes_exact_broken_install_behind_bundle(dashboard_home, tmp_path):
    home = dashboard_home
    bundle = _write_plugin(tmp_path / "bundled", "demo", "name: demo\n")
    target = _write_plugin(home / "plugins", "demo", "name: [\n")
    sibling = _write_plugin(home / "plugins", "other/demo", "name: sibling\n")
    plugins_cmd._write_install_metadata({"demo": {"pinned": True, "revision": "a" * 40}})

    assert plugins_cmd.dashboard_remove_user_plugin("demo")["ok"]
    assert not target.exists()
    assert "demo" not in plugins_cmd._read_install_metadata()
    assert not plugins_cmd.dashboard_remove_user_plugin("demo")["ok"]
    assert bundle.is_dir() and sibling.is_dir()
