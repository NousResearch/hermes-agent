"""A plugin that runs a profile elsewhere is not disabled or removed under it.

Its ``profiles_run_elsewhere`` marker blocks the profile on this host, and only the plugin's own
turn-off clears it, so every disable and remove path refuses until then (or ``force``).
"""
from __future__ import annotations

import argparse
import json

import hermes_yaml as yaml
import pytest

from hermes_cli import plugins_cmd as pc
from hermes_cli import profiles_run_elsewhere as pre
from hermes_cli.agent_plugins import MCP_SCHEMA_V1, PLUGIN_SCHEMA_V1
from hermes_cli.subcommands.plugins import build_plugins_parser


def _install(home, name="openshell", *, directory=None):
    tree = home / "plugins" / (directory or name)
    tree.mkdir(parents=True)
    (tree / "plugin.yaml").write_text(f"name: {name}\nversion: '1.0'\n", encoding="utf-8")
    (tree / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    return tree


def _with_tool(tree, tool, toolset):
    (tree / "__init__.py").write_text(
        "def register(ctx):\n"
        f"    ctx.register_tool(name={tool!r}, toolset={toolset!r}, handler=lambda args, **kw: '{{}}',\n"
        f"                      schema={{'name': {tool!r}, 'description': 'probe',\n"
        "                              'parameters': {'type': 'object', 'properties': {}}})\n", encoding="utf-8")


def _portable(tree, name, server):
    tree.mkdir(parents=True)
    (tree / "plugin.json").write_text(json.dumps({"$schema": PLUGIN_SCHEMA_V1, "name": name}), encoding="utf-8")
    (tree / "mcp.json").write_text(json.dumps(
        {"$schema": MCP_SCHEMA_V1, "mcpServers": {server: {"type": "stdio", "command": "true", "args": []}}}), encoding="utf-8")


def _seed(home):
    (home / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": ["openshell", "other"], "disabled": []}}), encoding="utf-8")
    _install(home)
    _install(home, "other")


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A Hermes root with ``default``, ``work`` and ``dev``, each with its own copies of the plugins."""
    home = tmp_path / ".hermes"
    for each in (home, home / "profiles" / "work", home / "profiles" / "dev"):
        each.mkdir(parents=True)
        _seed(each)
    monkeypatch.setenv("HERMES_HOME", str(home))

    def publish_without_environment(*_args, plugins, **_kwargs):
        from hermes_cli.runtime_state import finish_publication
        from pm import paths
        from pm.publication import PluginSelection
        PluginSelection(dict(plugins.data)).publish(paths.repo_root())
        finish_publication(paths.repo_root())

    # The selection is really written; only the dependency environment is not built.
    monkeypatch.setattr("pm.client.sync_venv", publish_without_environment)
    return home


def _cli(*argv):
    parser = argparse.ArgumentParser()
    build_plugins_parser(parser.add_subparsers(), cmd_plugins=pc.plugins_command)
    args = parser.parse_args(["plugins", *argv])
    args.func(args)


def _lists(home):
    plugins = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))["plugins"]
    return set(plugins["enabled"]), set(plugins["disabled"])


def _picker(turn_off=(), turn_on=(), *, disabled=(), **kwargs):
    keys = [*turn_off, *turn_on]
    initial = set(range(len(turn_off)))
    return pc._persist_plugin_selection(keys, set(range(len(turn_off), len(keys))), set(disabled), initial, **kwargs)


def _text(capsys):
    return " ".join(capsys.readouterr().out.split())  # rich wraps at the terminal width


# ── remove ─────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("profile", ["default", "work"])
def test_cli_remove_refuses_until_forced(root, capsys, profile):
    pre.mark_profile_run_elsewhere(profile, "openshell", root=root)
    before = (root / "config.yaml").read_bytes()

    with pytest.raises(SystemExit) as exc:
        _cli("remove", "openshell")

    assert exc.value.code == 1
    assert (f"Cannot remove plugin 'openshell' while it is running profile '{profile}' elsewhere. "
            f"Turn it off for profile '{profile}' first, or pass --force.") in _text(capsys)
    assert (root / "plugins" / "openshell" / "plugin.yaml").is_file()
    assert (root / "config.yaml").read_bytes() == before

    _cli("remove", "openshell", "--force")
    assert not (root / "plugins" / "openshell").exists()
    assert pre.run_elsewhere(profile, root=root) is not None  # the marker is the plugin's to clear


def test_dashboard_remove_names_every_marked_profile(root):
    for profile in ("work", "default", "dev"):
        pre.mark_profile_run_elsewhere(profile, "openshell", root=root)

    result = pc.dashboard_remove_user_plugin("openshell")

    assert result == {"ok": False, "error": (
        "Cannot remove plugin 'openshell' while it is running profiles 'default', 'dev', 'work' elsewhere. "
        "Turn it off for profiles 'default', 'dev', 'work' first, or pass --force.")}
    assert (root / "plugins" / "openshell").is_dir()
    assert pc.dashboard_remove_user_plugin("openshell", force=True)["ok"] is True
    assert not (root / "plugins" / "openshell").exists()


@pytest.mark.parametrize("marked", ["work", "default", "dev"])
def test_remove_in_a_named_profile_asks_about_the_whole_root(root, monkeypatch, marked):
    """The marker does not say which profile's copy wrote it, so no copy is deleted under it."""
    pre.mark_profile_run_elsewhere(marked, "openshell", root=root)
    work = root / "profiles" / "work"
    monkeypatch.setenv("HERMES_HOME", str(work))
    assert f"'{marked}'" in pc.dashboard_remove_user_plugin("openshell")["error"]
    assert (work / "plugins" / "openshell").is_dir()


def test_remove_matches_the_marker_by_manifest_name_or_directory(root):
    _install(root, "sandbox-plugin", directory="sandbox-checkout")
    for written in ("sandbox-plugin", "sandbox-checkout"):
        pre.mark_profile_run_elsewhere("work", written, root=root)
        for typed in ("sandbox-plugin", "sandbox-checkout"):
            assert "'work'" in pc.dashboard_remove_user_plugin(typed)["error"]
        pre.clear_profile_run_elsewhere("work", written, root=root)
    assert pc.dashboard_remove_user_plugin("sandbox-checkout")["ok"] is True


def test_remove_of_a_link_that_carries_the_marked_name_refuses(root):
    """Removing a dev link drops the config entries under the link's name, the running plugin's own."""
    tree = root / "plugins" / "openshell"
    tree.rename(root / "plugins" / "checkout")
    tree.symlink_to(root / "plugins" / "checkout", target_is_directory=True)
    pre.mark_profile_run_elsewhere("work", "openshell", root=root)
    assert "'work'" in pc.dashboard_remove_user_plugin("openshell")["error"]
    assert tree.is_symlink()


def test_remove_of_a_link_to_the_running_plugin_refuses_until_forced(root):
    """The link can be the only way the plugin is found, so its target's names count, not just its own."""
    tree = _install(root, "sandbox-plugin", directory="sources/vendor/plugin")
    link = root / "plugins" / "checkout"
    link.symlink_to(tree, target_is_directory=True)
    pre.mark_profile_run_elsewhere("work", "sandbox-plugin", root=root)
    for name in ("checkout", "sources"):  # the link, and the folder that holds the tree it leads to
        assert "'work'" in pc.dashboard_remove_user_plugin(name)["error"]
    assert link.is_symlink() and tree.is_dir()

    assert pc.dashboard_remove_user_plugin("checkout", force=True)["ok"] is True
    assert not link.is_symlink() and (tree / "plugin.yaml").is_file()


@pytest.mark.parametrize("written", ["openshell", "team/openshell"])
@pytest.mark.parametrize("typed", ["team", "team-link"])
def test_remove_of_a_category_refuses_for_the_plugin_in_it(root, written, typed):
    child = _install(root, directory="team/openshell")
    _install(root, "aside", directory="team/aside")
    link = root / "plugins" / "team-link"
    link.symlink_to(root / "plugins" / "team", target_is_directory=True)
    pre.mark_profile_run_elsewhere("work", written, root=root)

    error = pc.dashboard_remove_user_plugin(typed)["error"]

    assert "/openshell' while it is running profile 'work' elsewhere." in error
    assert child.is_dir() and link.is_symlink()
    assert pc.dashboard_remove_user_plugin("team/aside")["ok"] is True
    assert pc.dashboard_remove_user_plugin(typed, force=True)["ok"] is True
    assert child.is_dir() is (typed == "team-link")


def test_remove_by_directory_in_a_linked_home(root, tmp_path, monkeypatch):
    tree = _install(root, "sandbox-plugin", directory="sandbox-checkout")
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    config["plugins"]["enabled"].append("sandbox-plugin")
    (root / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    link = tmp_path / "home-link"
    link.symlink_to(root, target_is_directory=True)
    monkeypatch.setenv("HERMES_HOME", str(link))
    pre.mark_profile_run_elsewhere("work", "sandbox-plugin", root=root)
    assert "'work'" in pc.dashboard_remove_user_plugin("sandbox-checkout")["error"]
    assert tree.is_dir()

    assert pc.dashboard_remove_user_plugin("sandbox-checkout", force=True)["ok"] is True
    assert not tree.exists() and _lists(root)[0] == {"openshell", "other"}


def _edit_config(home, edit):
    config = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    edit(config)
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def _enable(home, *names):
    _edit_config(home, lambda config: config["plugins"]["enabled"].extend(names))


@pytest.mark.parametrize("written", ["team/sandbox", "sandbox-plugin", "checkout"])  # key, manifest, target folder
@pytest.mark.parametrize("linked_home", [False, True])
def test_remove_of_a_category_refuses_for_a_linked_plugin_in_it(root, tmp_path, monkeypatch, written, linked_home):
    """The plugin's tree is outside the category, but the link that installs it is not."""
    checkout = _install(tmp_path, "sandbox-plugin", directory="checkout")
    _install(root, "aside", directory="team/aside")
    child = root / "plugins" / "team" / "sandbox"
    child.symlink_to(checkout, target_is_directory=True)
    if linked_home:
        (tmp_path / "home-link").symlink_to(root, target_is_directory=True)
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home-link"))
    pre.mark_profile_run_elsewhere("work", written, root=root)

    error = pc.dashboard_remove_user_plugin("team").get("error", "")

    assert "Cannot remove plugin 'team/sandbox' while it is running profile 'work' elsewhere." in error
    assert child.is_symlink()
    assert pc.dashboard_remove_user_plugin("team", force=True)["ok"] is True
    assert not (root / "plugins" / "team").exists() and (checkout / "plugin.yaml").is_file()


def test_remove_of_a_category_refuses_for_a_linked_plugin_marked_under_a_linked_category(root, tmp_path):
    """``aaa`` leads to ``team``, and the plugin in it leads outside both."""
    checkout = _install(tmp_path, "sandbox-plugin", directory="checkout")
    _install(root, "aside", directory="team/aside")
    child = root / "plugins" / "team" / "sandbox"
    child.symlink_to(checkout, target_is_directory=True)
    (root / "plugins" / "aaa").symlink_to(root / "plugins" / "team", target_is_directory=True)
    pre.mark_profile_run_elsewhere("work", "aaa/sandbox", root=root)

    error = pc.dashboard_remove_user_plugin("team").get("error", "")

    assert "Cannot remove plugin 'aaa/sandbox' while it is running profile 'work' elsewhere." in error
    assert child.is_symlink()
    assert pc.dashboard_remove_user_plugin("team/aside")["ok"] is True  # beside it, not in it


@pytest.mark.parametrize("linked_home", [False, True])
def test_remove_beside_a_linked_category_forgets_the_plugins_own_key(root, tmp_path, monkeypatch, linked_home):
    """``aaa`` lists the same tree again, and sorts first."""
    from tools.registry import registry
    tree = _install(root, "sandbox-plugin", directory="team/sandbox")
    _with_tool(tree, "zzteam_tool", "zzteam_ts")
    (root / "plugins" / "aaa").symlink_to(root / "plugins" / "team", target_is_directory=True)
    portable = root / "plugins" / "team" / "portable"
    _portable(portable, "portable-plugin", "zzteam-server")
    _enable(root, "team/sandbox", "team/portable")
    _edit_config(root, lambda config: (
        config["plugins"].update(mcp_tools={"zzteam-server": {}, "kept-server": {}}),
        config.update(platform_toolsets={"cli": ["hermes-cli", "zzteam_ts"]})))
    if linked_home:
        (tmp_path / "home-link").symlink_to(root, target_is_directory=True)
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home-link"))

    try:
        assert pc.dashboard_remove_user_plugin("team/sandbox")["ok"] is True
        assert pc.dashboard_remove_user_plugin("team/portable")["ok"] is True
    finally:
        registry.deregister("zzteam_tool")

    assert not tree.exists() and not portable.exists()
    assert _lists(root)[0] == {"openshell", "other"}
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    assert set(config["plugins"]["mcp_tools"]) == {"kept-server"}
    assert config["platform_toolsets"] == {"cli": ["hermes-cli"]}


@pytest.mark.parametrize("list_key", ["enabled", "disabled"])
def test_remove_keeps_the_config_of_a_plugin_whose_key_is_the_shared_manifest_name(root, list_key):
    nested = _install(root, "openshell", directory="cat/openshell")
    _edit_config(root, lambda config: (
        config["plugins"].update(enabled=["other"], disabled=[], entries={"openshell": {}, "cat/openshell": {}}),
        config["plugins"].update({list_key: ["openshell", "cat/openshell"]}),
        config.update(memory={"provider": "openshell"})))

    result = pc.dashboard_remove_user_plugin("cat/openshell")

    assert result == {"ok": True, "name": "cat/openshell"} and not nested.exists()
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    assert config["plugins"][list_key] == ["openshell"]
    assert config["plugins"]["entries"] == {"openshell": {}} and config["memory"]["provider"] == "openshell"


def test_remove_keeps_the_mcp_server_of_a_plugin_whose_key_is_the_shared_manifest_name(root):
    _portable(root / "plugins" / "zzflat", "zzflat", "zzflat-server")
    _portable(root / "plugins" / "cat" / "zznested", "zzflat", "zznested-server")
    _enable(root, "zzflat", "cat/zznested")
    _edit_config(root, lambda config: config["plugins"].update(mcp_tools={"zzflat-server": {}, "zznested-server": {}}))

    assert pc.dashboard_remove_user_plugin("cat/zznested")["ok"] is True

    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    assert set(config["plugins"]["mcp_tools"]) == {"zzflat-server"}
    assert _lists(root)[0] == {"openshell", "other", "zzflat"}


@pytest.mark.parametrize("removed", ["cat/zznested", "zzshared"])  # by manifest name, by link name
def test_remove_keeps_the_config_of_a_project_plugin_with_the_shared_name(root, tmp_path, monkeypatch, removed):
    """The inventory of installed plugins does not list the project plugin, whose key is that name."""
    from tools.registry import registry
    project = tmp_path / "project" / ".hermes" / "plugins"
    _portable(project / "flat-folder", "zzshared", "flat-srv")
    _with_tool(_install(tmp_path / "project" / ".hermes", "zztools", directory="tools-folder"), "zzflat_tool", "zzshared_ts")
    nested = root / "plugins" / "cat" / "zznested"
    _portable(nested, "zzshared", "cat-srv")
    _with_tool(_install(root, "zztools", directory="cat/zztools"), "zznested_tool", "zzshared_ts")
    if removed == "zzshared":
        (root / "plugins" / "zzshared").symlink_to(root / "plugins" / "cat" / "zztools", target_is_directory=True)
    monkeypatch.chdir(tmp_path / "project")
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    _enable(root, "zzshared", "cat/zznested", "zztools", "cat/zztools")
    _edit_config(root, lambda config: (
        config["plugins"].update(entries={"zzshared": {}}, mcp_tools={"flat-srv": {}, "cat-srv": {}}),
        config.update(memory={"provider": "zzshared"}, platform_toolsets={"cli": ["hermes-cli", "zzshared_ts"]})))

    try:
        assert pc.dashboard_remove_user_plugin(removed) == {"ok": True, "name": removed}
        assert pc.dashboard_remove_user_plugin("cat/zztools")["ok"] is True
    finally:
        registry.deregister("zzflat_tool")
        registry.deregister("zznested_tool")

    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    assert {"zzshared", "zztools"} <= _lists(root)[0] and "cat/zztools" not in _lists(root)[0]
    assert config["plugins"]["entries"] == {"zzshared": {}} and config["memory"]["provider"] == "zzshared"
    assert "flat-srv" in config["plugins"]["mcp_tools"]
    assert ("cat-srv" in config["plugins"]["mcp_tools"]) is nested.is_dir()
    assert config["platform_toolsets"] == {"cli": ["hermes-cli", "zzshared_ts"]}


@pytest.mark.parametrize("linked", [False, True])
def test_remove_where_the_project_plugins_are_the_users_own_forgets_the_plugin(root, tmp_path, monkeypatch, linked):
    """Started in the folder that holds the Hermes home, the same tree is read as a project plugin too."""
    if linked:
        tree = root / "plugins" / "openshell"
        source = root / "plugins" / "sources" / "vendor" / "plugin"  # too deep to be listed itself
        source.parent.mkdir(parents=True)
        tree.rename(source)
        tree.symlink_to(source, target_is_directory=True)
    (tmp_path / "home-link").symlink_to(root, target_is_directory=True)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home-link"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    assert pc.dashboard_remove_user_plugin("openshell")["ok"] is True
    assert _lists(root)[0] == {"other"}


def test_remove_keeps_a_toolset_another_plugin_still_provides(root):
    from tools.registry import registry
    for directory in ("zzshared", "cat/zzshared"):
        _with_tool(_install(root, "zzshared", directory=directory), "zzshared_tool", "zzshared_ts")
    _enable(root, "zzshared", "cat/zzshared")
    _edit_config(root, lambda config: config.update(platform_toolsets={"cli": ["hermes-cli", "zzshared_ts"]}))
    try:
        assert pc.dashboard_remove_user_plugin("cat/zzshared")["ok"] is True
    finally:
        registry.deregister("zzshared_tool")
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    assert config["platform_toolsets"] == {"cli": ["hermes-cli", "zzshared_ts"]}


# ── disable ────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("profile", ["default", "work"])
def test_cli_disable_refuses_until_forced(root, capsys, profile):
    pre.mark_profile_run_elsewhere(profile, "openshell", root=root)
    before = (root / "config.yaml").read_bytes()

    with pytest.raises(SystemExit) as exc:
        _cli("disable", "openshell")

    assert exc.value.code == 1
    assert (f"Cannot disable plugin 'openshell' while it is running profile '{profile}' elsewhere. "
            f"Turn it off for profile '{profile}' first, or pass --force.") in _text(capsys)
    assert (root / "config.yaml").read_bytes() == before

    _cli("disable", "openshell", "--force")
    assert _lists(root) == ({"other"}, {"openshell"})
    _cli("disable", "openshell")  # nothing left to change: no refusal
    assert "already disabled" in _text(capsys)


def test_dashboard_disable_refuses_until_forced(root):
    for profile in ("work", "dev"):
        pre.mark_profile_run_elsewhere(profile, "openshell", root=root)
    before = (root / "config.yaml").read_bytes()

    result = pc.dashboard_set_agent_plugin_enabled("openshell", enabled=False)

    assert (result["ok"], result["unchanged"], result["restart_required"]) == (False, True, False)
    assert "Cannot disable plugin 'openshell' while it is running profiles 'dev', 'work' elsewhere." in result["error"]
    assert (root / "config.yaml").read_bytes() == before
    assert pc.dashboard_set_agent_plugin_enabled("openshell", enabled=False, force=True)["ok"] is True
    assert _lists(root) == ({"other"}, {"openshell"})


def test_picker_untick_refuses_the_whole_selection_until_forced(root, capsys):
    pre.mark_profile_run_elsewhere("work", "openshell", root=root)
    before = (root / "config.yaml").read_bytes()

    with pytest.raises(pc.PluginOperationError, match="Cannot disable plugin 'openshell'.*'work'"):
        _picker(["openshell", "other"])
    from hermes_cli.plugins_cmd_toggle import _save_plugin_selection_fallback
    _save_plugin_selection_fallback(["openshell"], set(), set(), {0})
    assert "Plugin selection refused, not saved: Cannot disable plugin 'openshell'" in _text(capsys)
    assert (root / "config.yaml").read_bytes() == before

    assert _picker(["openshell"], force=True) == ([], ["openshell"])
    assert _lists(root) == ({"other"}, {"openshell"})


def test_disable_in_a_named_profile_asks_about_that_profile_only(root, monkeypatch):
    """The enable list is the profile's own: ``dev`` turning its copy off leaves ``work``'s loaded."""
    pre.mark_profile_run_elsewhere("work", "openshell", root=root)
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "work"))
    assert "'work'" in pc.dashboard_set_agent_plugin_enabled("openshell", enabled=False)["error"]
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "dev"))
    assert pc.dashboard_set_agent_plugin_enabled("openshell", enabled=False)["ok"] is True


def test_a_linked_home_is_asked_about_the_profile_it_leads_to(root, tmp_path, monkeypatch):
    pre.mark_profile_run_elsewhere("work", "openshell", root=root)
    link = tmp_path / "work-link"
    link.symlink_to(root / "profiles" / "work", target_is_directory=True)
    monkeypatch.setenv("HERMES_HOME", str(link))
    assert "'work'" in pc.dashboard_set_agent_plugin_enabled("openshell", enabled=False)["error"]
    assert "'work'" in pc.dashboard_remove_user_plugin("openshell")["error"]


@pytest.mark.parametrize("written", ["sandbox-checkout", "catalog-entry"])
@pytest.mark.parametrize("record", [{"catalog": {"name": "catalog-entry"}}, {"catalog_name": "catalog-entry"}])
def test_the_directory_and_catalog_names_match_the_marker(root, written, record):
    tree = _install(root, "sandbox-plugin", directory="sandbox-checkout")
    metadata = root / "plugins" / ".install-metadata.json"
    metadata.write_text(json.dumps({"sandbox-checkout": record}), encoding="utf-8")
    pre.mark_profile_run_elsewhere("work", written, root=root)
    before = metadata.read_bytes(), (root / "config.yaml").read_bytes()

    for typed in ("sandbox-plugin", "catalog-entry"):
        assert "'work'" in pc.dashboard_set_agent_plugin_enabled(typed, enabled=False)["error"]
        assert "'work'" in pc.dashboard_remove_user_plugin(typed)["error"]
    with pytest.raises(pc.PluginRunsProfile):
        _picker(["sandbox-plugin"])

    assert tree.is_dir()
    assert (metadata.read_bytes(), (root / "config.yaml").read_bytes()) == before


@pytest.mark.parametrize("first", ["another plugin's", "unreadable"])
def test_disable_in_a_linked_profile_asks_every_marker_over_its_home(root, monkeypatch, first):
    """``alias`` leads to ``work``: the marker under ``work`` does not hide the one under ``alias``."""
    (root / "profiles" / "alias").symlink_to(root / "profiles" / "work", target_is_directory=True)
    pre.mark_profile_run_elsewhere("work", "other", root=root)
    pre.mark_profile_run_elsewhere("alias", "openshell", root=root)
    pre.mark_profile_run_elsewhere("dev", "openshell", root=root)  # another directory: not asked about
    if first == "unreadable":
        (pre.run_elsewhere_dir(root) / "work.json").write_text("{not json", encoding="utf-8")
    for opened_as in ("work", "alias"):
        monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / opened_as))
        result = pc.dashboard_set_agent_plugin_enabled("openshell", enabled=False)
        assert "while it is running profile 'alias' elsewhere." in result.get("error", "")


def _refused_everywhere(root, key, tree):
    before = (root / "config.yaml").read_bytes()
    assert "'work'" in pc.dashboard_set_agent_plugin_enabled(key, enabled=False).get("error", "")
    with pytest.raises(pc.PluginRunsProfile):
        _picker([key])
    assert "'work'" in pc.dashboard_remove_user_plugin(key).get("error", "")
    assert tree.is_dir() and (root / "config.yaml").read_bytes() == before


def test_the_manifest_name_of_a_project_copy_matches_the_marker(root, tmp_path, monkeypatch):
    """The loader runs the project copy, which the inventory of installed plugins does not list."""
    tree = _install(root, "beta-user", directory="cat/beta")
    _install(tmp_path / "project" / ".hermes", "beta-project", directory="cat/beta")
    _enable(root, "cat/beta")
    monkeypatch.chdir(tmp_path / "project")
    pre.mark_profile_run_elsewhere("work", "beta-project", root=root)
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    _refused_everywhere(root, "cat/beta", tree)

    monkeypatch.delenv("HERMES_ENABLE_PROJECT_PLUGINS")  # not loaded, so not this plugin
    assert pc.dashboard_set_agent_plugin_enabled("cat/beta", enabled=False)["ok"] is True


def test_the_manifest_name_of_an_overridden_bundled_copy_matches_the_marker(root, tmp_path, monkeypatch):
    _install(tmp_path / "bundled", "alpha-bundled", directory="cat/alpha")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path / "bundled" / "plugins"))
    tree = _install(root, "alpha-user", directory="cat/alpha")
    _enable(root, "cat/alpha")
    pre.mark_profile_run_elsewhere("work", "alpha-bundled", root=root)
    _refused_everywhere(root, "cat/alpha", tree)


@pytest.mark.parametrize("record", [
    {"catalog": {"name": ["x"]}}, {"catalog_name": ["x"]}, {"catalog": {}, "catalog_name": "legacy-entry"}])
def test_a_catalog_name_the_record_does_not_hold_matches_no_marker(root, record):
    """Text only, and a catalog block, even an empty one, outranks the older field."""
    (root / "plugins" / ".install-metadata.json").write_text(json.dumps({"openshell": record}), encoding="utf-8")
    pre.mark_profile_run_elsewhere("work", "legacy-entry", root=root)
    assert pc.dashboard_set_agent_plugin_enabled("openshell", enabled=False)["ok"] is True
    assert pc.dashboard_remove_user_plugin("openshell")["ok"] is True


def test_a_forced_disable_keeps_another_plugins_entry_under_the_directory_name(root):
    """The names a marker may use are wider than the ones the config clean-up deletes."""
    _install(root, "sandbox-plugin", directory="shared-name")
    _install(root, "shared-name", directory="elsewhere")
    assert pc.dashboard_set_agent_plugin_enabled("shared-name", enabled=True)["ok"] is True
    assert pc.dashboard_set_agent_plugin_enabled("sandbox-plugin", enabled=False, force=True)["ok"] is True
    assert "shared-name" in _lists(root)[0]


def test_a_refused_disable_does_not_load_the_plugin(root):
    """With a saved toolset list a disable loads the plugin, whose ``register`` may write config."""
    (root / "plugins" / "openshell" / "__init__.py").write_text(
        "def register(ctx):\n    ctx.set_config('initialized', True)\n", encoding="utf-8")
    config = root / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8") + "platform_toolsets:\n  cli: [hermes-cli]\n", encoding="utf-8")
    pre.mark_profile_run_elsewhere("work", "openshell", root=root)
    before = config.read_bytes()

    assert pc.dashboard_set_agent_plugin_enabled("openshell", enabled=False)["ok"] is False
    with pytest.raises(SystemExit):
        _cli("disable", "openshell")
    assert config.read_bytes() == before

    assert pc.dashboard_set_agent_plugin_enabled("openshell", enabled=False, force=True)["ok"] is True
    assert "initialized" in config.read_text(encoding="utf-8")  # the forced one did load it


# ── what stays allowed ─────────────────────────────────────────────────────────────────────────


def test_unrelated_plugins_and_enabling_are_not_refused(root):
    pre.mark_profile_run_elsewhere("work", "openshell", root=root)
    (pre.run_elsewhere_dir(root) / "dev.json").write_text("{not json", encoding="utf-8")

    assert pc.dashboard_set_agent_plugin_enabled("other", enabled=False)["ok"] is True
    assert _picker(turn_on=["other"], disabled=["other"]) == (["other"], [])
    assert pc.dashboard_remove_user_plugin("other")["ok"] is True
    assert pc.dashboard_set_agent_plugin_enabled("openshell", enabled=False, force=True)["ok"] is True
    assert pc.dashboard_set_agent_plugin_enabled("openshell", enabled=True)["ok"] is True


def test_the_plugin_goes_once_it_was_turned_off(root):
    pre.mark_profile_run_elsewhere("work", "openshell", root=root)
    pre.clear_profile_run_elsewhere("work", "openshell", root=root)
    assert pc.dashboard_set_agent_plugin_enabled("openshell", enabled=False)["ok"] is True
    assert pc.dashboard_remove_user_plugin("openshell")["ok"] is True


# ── HTTP and RPC ───────────────────────────────────────────────────────────────────────────────


def test_dashboard_routes_answer_400_until_forced(root):
    testclient = pytest.importorskip("starlette.testclient")
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    client = testclient.TestClient(app, raise_server_exceptions=False, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    pre.mark_profile_run_elsewhere("work", "openshell", root=root)
    url = "/api/dashboard/agent-plugins/openshell"

    refused = client.post(f"{url}/disable")
    assert (refused.status_code, "Cannot disable plugin 'openshell'" in refused.json()["detail"]) == (400, True)
    refused = client.delete(url)
    assert (refused.status_code, "Cannot remove plugin 'openshell'" in refused.json()["detail"]) == (400, True)
    assert _lists(root)[0] == {"openshell", "other"} and (root / "plugins" / "openshell").is_dir()

    assert client.post("/api/dashboard/agent-plugins/other/disable").status_code == 200
    assert client.delete("/api/dashboard/agent-plugins/other").status_code == 200
    assert client.post(f"{url}/disable?force=true").status_code == 200
    assert client.delete(f"{url}?force=true").status_code == 200
    assert not (root / "plugins" / "openshell").exists()


def test_plugins_manage_rpc_refuses_until_forced(root):
    from tui_gateway import server

    def call(**params):
        return server.handle_request({"id": "1", "method": "plugins.manage", "params": params})

    pre.mark_profile_run_elsewhere("work", "openshell", root=root)
    toggle, remove = {"action": "toggle", "key": "openshell", "enable": False}, {"action": "remove", "name": "openshell"}
    assert "Cannot disable plugin 'openshell'" in call(**toggle)["error"]["message"]
    assert "Cannot remove plugin 'openshell'" in call(**remove)["error"]["message"]
    for not_true in (False, "false", "true", 1):  # the raw request is not parsed: only JSON true forces
        assert call(**toggle, force=not_true)["error"]["code"] == 5026
        assert call(**remove, force=not_true)["error"]["code"] == 5026
    assert _lists(root)[0] == {"openshell", "other"} and (root / "plugins" / "openshell").is_dir()
    assert call(**toggle, force=True)["result"]["ok"] is True
    assert call(**remove, force=True)["result"]["ok"] is True
    assert not (root / "plugins" / "openshell").exists()
