"""Gateway ``plugins.manage remove`` — the Desktop Plugins hub's Uninstall door.

Drives the real ``hermes_cli.plugins_cmd`` removal core against a temp HERMES_HOME so the RPC is
proven to delete the plugin tree AND its install metadata, and to refuse anything that is not a user
install under ``<HERMES_HOME>/plugins/``.
"""

import json

import pytest

from tui_gateway import server


@pytest.fixture
def plugins_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    (home / "plugins" / "demo-plugin").mkdir(parents=True)
    (home / "plugins" / "demo-plugin" / "plugin.yaml").write_text("name: demo-plugin\nversion: 1.0.0\n", encoding="utf-8")
    (home / "plugins" / ".install-metadata.json").write_text(
        json.dumps({"demo-plugin": {"pinned_sha": "a" * 40}, "other": {"pinned_sha": "b" * 40}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _remove(name):
    return server.handle_request({"id": "1", "method": "plugins.manage", "params": {"action": "remove", "name": name}})


def test_remove_deletes_user_install_and_its_metadata(plugins_home):
    resp = _remove("demo-plugin")

    assert resp["result"] == {"ok": True, "name": "demo-plugin"}
    assert not (plugins_home / "plugins" / "demo-plugin").exists()
    metadata = json.loads((plugins_home / "plugins" / ".install-metadata.json").read_text(encoding="utf-8"))
    assert "demo-plugin" not in metadata and "other" in metadata  # sibling metadata survives


def test_remove_refuses_missing_name_and_unknown_plugin(plugins_home):
    resp = server.handle_request({"id": "1", "method": "plugins.manage", "params": {"action": "remove"}})
    assert resp["error"]["code"] == 4019

    resp = _remove("../not-a-plugin")
    assert "error" in resp
    assert (plugins_home / "plugins" / "demo-plugin").exists()


def _write_tool_plugin(plugin, name, tool_name):
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "lazy.py").write_text('RESULT = "{}"\n', encoding="utf-8")
    (plugin / "plugin.yaml").write_text(f"name: {name}\nversion: 1.0.0\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(
        f'''def run(args, **kwargs):
    from .lazy import RESULT
    return RESULT

def register(ctx):
    ctx.register_tool(
        name={tool_name!r},
        toolset={name!r},
        schema={{"name": {tool_name!r}, "description": "Test tool",
                "parameters": {{"type": "object", "properties": {{}}}}}},
        handler=run,
    )
''',
        encoding="utf-8",
    )


def _start_gateway(home, monkeypatch, enabled, *, disabled=(), isolation="in-process"):
    from hermes_cli.config import load_config, save_config
    from hermes_cli.plugins import discover_plugins

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_DESKTOP", "1")
    monkeypatch.setenv("HERMES_TUI_TOOLSETS", "remove-probe,second-probe,keep-probe")
    monkeypatch.setattr(server, "_resolve_agent_model_runtime", lambda *_: (
        "test-model", {"provider": "custom", "base_url": "https://example.invalid/v1", "api_key": "test-key"},
    ))

    config = load_config()
    config["plugins"]["enabled"] = enabled
    config["plugins"]["disabled"] = list(disabled)
    config["plugins"]["isolation"] = isolation
    config["model"] = {"context_length": 128_000}
    config["tools"]["tool_search"]["enabled"] = "off"
    save_config(config)
    discover_plugins(force=True)

    def new_chat_tools():
        response = server.handle_request({"id": "create", "method": "session.create", "params": {"cwd": str(home)}})
        sid = response["result"]["session_id"]
        try:
            session = server._sessions[sid]
            server._start_agent_build(sid, session)
            assert session["agent_ready"].wait(15)
            assert session["agent"] is not None, session.get("agent_error")
            return set(session["agent"].valid_tool_names)
        finally:
            server.handle_request({"id": "close", "method": "session.close", "params": {"session_id": sid}})

    return new_chat_tools


@pytest.mark.parametrize("symlink", [False, True], ids=["directory", "symlink"])
@pytest.mark.parametrize("category", [False, True], ids=["plugin", "category"])
def test_remove_drops_only_the_removed_plugins_tools_from_new_chats(tmp_path, monkeypatch, symlink, category):
    from hermes_cli.plugins import get_plugin_manager

    plugins = tmp_path / "plugins"
    install = plugins / ("group" if category else "remove-probe-install")
    # Keep the symlink target beyond the discovery depth so only the alias loads.
    target = plugins / "sources" / "vendor" / install.name if symlink else install
    _write_tool_plugin(plugins / "keep-probe", "keep-probe", "kept_probe_tool")
    _write_tool_plugin(target / "remove-probe" if category else target, "remove-probe", "removed_probe_tool")
    removed_tools = {"removed_probe_tool"}
    if category:
        _write_tool_plugin(target / "second-probe", "second-probe", "second_probe_tool")
        removed_tools.add("second_probe_tool")
    if symlink:
        install.symlink_to(target, target_is_directory=True)

    removed_keys = ["group/remove-probe", "group/second-probe"] if category else ["remove-probe"]
    new_chat_tools = _start_gateway(tmp_path, monkeypatch, ["keep-probe", *removed_keys])
    assert removed_tools | {"kept_probe_tool"} <= new_chat_tools()
    manager = get_plugin_manager()
    kept = manager._plugins["keep-probe"]
    assert _remove(install.name if symlink or category else "remove-probe")["result"]["ok"]
    assert not install.exists()
    assert target.exists() == symlink

    tools = new_chat_tools()
    assert tools.isdisjoint(removed_tools)
    assert "kept_probe_tool" in tools
    assert manager._plugins["keep-probe"] is kept


@pytest.mark.parametrize("category_link", [False, True], ids=["directory", "symlink"])
@pytest.mark.parametrize("rescan", [False, True])
def test_remove_category_unloads_a_missing_child_only_with_its_own_category(
    tmp_path, monkeypatch, category_link, rescan,
):
    _check_missing_child_removal(tmp_path, monkeypatch, category_link, rescan=rescan)


def test_remove_category_preserves_unobserved_child_keys(tmp_path, monkeypatch):
    from hermes_cli.config import load_config, save_config
    from hermes_cli.plugins import discover_plugins

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    home = tmp_path / "home"
    other_project = tmp_path / "other-project"
    _write_tool_plugin(tmp_path / ".hermes/plugins/group/keep-probe", "keep-probe", "kept_probe_tool")
    _write_tool_plugin(home / "plugins/group/second-probe", "second-probe", "second_probe_tool")
    _write_tool_plugin(other_project / ".hermes/plugins/group/missing", "remove-probe", "missing_probe_tool")
    _write_tool_plugin(other_project / ".hermes/plugins/group2/other", "second-probe", "other_probe_tool")
    _write_tool_plugin(other_project / ".hermes/plugins/group/grant-only", "keep-probe", "grant_only_probe_tool")
    kept = ["group/keep-probe", "group/missing", "group2/other"]
    chat = _start_gateway(home, monkeypatch, [*kept, "group/second-probe"])
    assert {"kept_probe_tool", "second_probe_tool"} <= chat()
    config = load_config()
    grant = {"allow_tool_override": True}
    config["plugins"]["entries"] = {key: grant for key in [*kept, "group/grant-only"]}
    save_config(config)

    assert _remove("group")["result"]["ok"]

    saved = load_config()["plugins"]
    assert sorted(saved["enabled"]) == kept
    assert saved["entries"] == {key: grant for key in [*kept, "group/grant-only"]}
    assert "kept_probe_tool" in chat()
    assert "second_probe_tool" not in chat()

    monkeypatch.chdir(other_project)
    discover_plugins(force=True)
    assert {"missing_probe_tool", "other_probe_tool"} <= chat()
    assert "grant_only_probe_tool" not in chat()
    assert load_config()["plugins"]["entries"] == saved["entries"]


@pytest.mark.parametrize("category_link", [False, True], ids=["directory", "symlink"])
@pytest.mark.parametrize("force", [False, True], ids=["ordinary-discovery", "forced-discovery"])
def test_remove_category_preserves_the_last_project_owner(tmp_path, monkeypatch, category_link, force):
    from hermes_cli.config import load_config, save_config
    from hermes_cli.plugins import discover_plugins, get_plugin_manager

    home = tmp_path / "home"
    group = home / "plugins/group"
    target = home / "plugins/__checkout__/group" if category_link else group
    child = target / "remove-probe"
    _write_tool_plugin(child, "remove-probe", "removed_probe_tool")
    if category_link:
        group.symlink_to(target, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    chat = _start_gateway(home, monkeypatch, ["group/remove-probe"])
    assert "removed_probe_tool" in chat()
    child.rename(tmp_path / "moved")

    project = tmp_path / "project"
    project_child = project / ".hermes/plugins/group/remove-probe"
    _write_tool_plugin(project_child, "remove-probe", "project_probe_tool")
    monkeypatch.chdir(project)
    config = load_config()
    enabled, disabled = ["remove-probe"], ["group/remove-probe"]
    grants = {"group/remove-probe": {"allow_tool_override": True}}
    config["plugins"].update(enabled=enabled, disabled=disabled, entries=grants)
    save_config(config)

    def rescan():
        if not force:
            get_plugin_manager().unload()
        discover_plugins(force=force)

    rescan()
    manager = get_plugin_manager()
    assert manager._installed_manifests["group/remove-probe"].path == str(project_child)
    assert "project_probe_tool" not in chat()
    monkeypatch.chdir(tmp_path)
    rescan()
    rescan()

    assert _remove("group")["result"]["ok"]
    assert not group.exists()
    saved = load_config()["plugins"]
    assert saved["enabled"] == enabled
    assert saved["disabled"] == disabled
    assert saved["entries"] == grants
    assert project_child.is_dir()

    monkeypatch.chdir(project)
    rescan()
    assert "project_probe_tool" not in chat()


@pytest.mark.parametrize(("project_scope", "previously_seen"), [
    ("visible", True), ("other-cwd", False), ("other-cwd", True), ("opt-out", False), ("opt-out", True),
])
def test_remove_empty_home_category_preserves_project_selection(
    tmp_path, monkeypatch, project_scope, previously_seen,
):
    from hermes_cli.config import load_config, save_config
    from hermes_cli.plugins import discover_plugins

    project = tmp_path / "project"
    home = tmp_path / "home"
    group = home / "plugins/group"
    group.mkdir(parents=True)
    _write_tool_plugin(project / ".hermes/plugins/group/remove-probe", "remove-probe", "removed_probe_tool")
    _write_tool_plugin(project / ".hermes/plugins/group/second-probe", "second-probe", "second_probe_tool")
    monkeypatch.chdir(project)
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    enabled = ["remove-probe", "group/second-probe"]
    disabled = ["group/remove-probe"]
    if not previously_seen:
        if project_scope == "other-cwd":
            monkeypatch.chdir(tmp_path)
        else:
            monkeypatch.delenv("HERMES_ENABLE_PROJECT_PLUGINS")
    chat = _start_gateway(home, monkeypatch, enabled, disabled=disabled)
    assert ("second_probe_tool" in chat()) == previously_seen
    assert "removed_probe_tool" not in chat()
    config = load_config()
    grants = {key: {"allow_tool_override": True} for key in [*disabled, "group/second-probe"]}
    config["plugins"]["entries"] = grants
    save_config(config)

    if project_scope == "other-cwd":
        monkeypatch.chdir(tmp_path)
    elif project_scope == "opt-out" and previously_seen:
        monkeypatch.delenv("HERMES_ENABLE_PROJECT_PLUGINS")
    discover_plugins(force=True)
    discover_plugins(force=True)
    assert _remove("group")["result"]["ok"]
    assert not group.exists()
    saved = load_config()["plugins"]
    assert saved["enabled"] == enabled
    assert saved["disabled"] == disabled
    assert saved["entries"] == grants

    monkeypatch.chdir(project)
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    discover_plugins(force=True)
    assert "second_probe_tool" in chat()
    assert "removed_probe_tool" not in chat()


@pytest.mark.platforms("posix")
def test_remove_unloads_a_missing_child_through_a_double_root(tmp_path, monkeypatch):
    storage = tmp_path / "store"
    storage.mkdir()
    (tmp_path / "plugins").symlink_to("/" + str(storage), target_is_directory=True)
    _check_missing_child_removal(tmp_path, monkeypatch, category_link=False)


def _check_missing_child_removal(tmp_path, monkeypatch, category_link, *, rescan=False):
    from hermes_cli.config import load_config
    from hermes_cli.plugins import discover_plugins
    from tools.registry import registry

    plugins = tmp_path / "plugins"
    group = plugins / "group"
    target = plugins / "__checkout__" / "group" if category_link else group
    child = target / "remove-probe"
    _write_tool_plugin(child, "remove-probe", "removed_probe_tool")
    _write_tool_plugin(target / "second-probe", "second-probe", "second_probe_tool")
    _write_tool_plugin(plugins / "keep-probe", "keep-probe", "kept_probe_tool")
    if category_link:
        group.symlink_to(target, target_is_directory=True)
    new_chat_tools = _start_gateway(tmp_path, monkeypatch, ["group/remove-probe", "group/second-probe", "keep-probe"])
    tools = {"removed_probe_tool", "second_probe_tool"}
    assert tools | {"kept_probe_tool"} <= new_chat_tools()

    child.rename(tmp_path / "moved")
    assert _remove("keep-probe")["result"]["ok"]
    assert tools <= new_chat_tools()
    if rescan:
        discover_plugins(force=True)
        discover_plugins(force=True)
        assert "removed_probe_tool" not in new_chat_tools()
        assert "second_probe_tool" in new_chat_tools()
    assert _remove("group")["result"]["ok"]
    assert not group.exists()
    assert all(registry.get_entry(name) is None for name in tools)
    assert tools.isdisjoint(new_chat_tools())
    assert load_config()["plugins"]["enabled"] == []

    # Reusing a child's key must require a new opt-in, even if it moved before removal.
    _write_tool_plugin(group / "remove-probe", "remove-probe", "replacement_probe_tool")
    discover_plugins(force=True)
    assert "replacement_probe_tool" not in new_chat_tools()
    assert registry.get_entry("replacement_probe_tool") is None


@pytest.mark.parametrize("moved", [False, True], ids=["present", "moved"])
@pytest.mark.parametrize("bridge", ["remove-probe", "__bridge__"])
def test_remove_category_breaks_an_indirect_link_to_a_checkout(tmp_path, monkeypatch, bridge, moved):
    from hermes_cli.plugins import discover_plugins
    from tools.registry import registry

    plugins = tmp_path / "plugins"
    target = plugins / "__checkout__" / "remove-probe"
    _write_tool_plugin(target, "remove-probe", "removed_probe_tool")
    middle = plugins / "group" / bridge
    middle.parent.mkdir()
    middle.symlink_to(target, target_is_directory=True)
    install = plugins / "remove-probe"
    install.symlink_to(middle, target_is_directory=True)
    new_chat_tools = _start_gateway(tmp_path, monkeypatch, ["remove-probe"])
    assert "removed_probe_tool" in new_chat_tools()
    if moved:
        target = target.rename(tmp_path / "moved")

    assert _remove("group")["result"]["ok"]
    assert target.is_dir() and install.is_symlink() and not install.exists()
    assert registry.get_entry("removed_probe_tool") is None
    assert "removed_probe_tool" not in new_chat_tools()
    discover_plugins(force=True)
    assert "removed_probe_tool" not in new_chat_tools()


@pytest.mark.parametrize("isolation", ["in-process", "host"])
@pytest.mark.parametrize("folder,alias", [
    ("remove-probe", "a-alias"), ("remove-probe", "z-alias"), ("a-backup", "remove-probe"),
])
def test_unlink_preserves_the_installation_regardless_of_discovery_order(tmp_path, monkeypatch, folder, alias, isolation):
    from hermes_cli.config import load_config
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from tools.registry import registry

    plugin = tmp_path / "plugins" / folder
    _write_tool_plugin(plugin, "remove-probe", "removed_probe_tool")
    (plugin.parent / alias).symlink_to(plugin, target_is_directory=True)
    new_chat_tools = _start_gateway(tmp_path, monkeypatch, ["remove-probe"], isolation=isolation)
    assert "removed_probe_tool" in new_chat_tools()
    manager = get_plugin_manager()
    loaded = manager._plugins["remove-probe"]
    assert manager._runs_in_plugin_host(loaded.manifest) == (isolation == "host")

    assert _remove(alias)["result"]["ok"]
    assert "removed_probe_tool" in new_chat_tools()
    assert manager._plugins["remove-probe"] is loaded
    entry = registry.get_entry("removed_probe_tool")
    assert entry is not None
    assert entry.handler({}) == "{}"
    assert "remove-probe" in load_config()["plugins"]["enabled"]
    discover_plugins(force=True)
    assert "removed_probe_tool" in new_chat_tools()
    assert _remove(plugin.name)["result"]["ok"]
    assert "removed_probe_tool" not in new_chat_tools()


@pytest.mark.parametrize("activation, unrelated", [
    ("remove-probe", False), ("group/a-backup", False), ("remove-probe", True),
])
def test_unlink_keeps_the_surviving_category_plugins_activation(tmp_path, monkeypatch, activation, unrelated):
    from hermes_cli.config import load_config
    from hermes_cli.plugins import discover_plugins, get_plugin_manager

    plugin = tmp_path / "plugins" / "group" / "a-backup"
    _write_tool_plugin(plugin, "remove-probe", "removed_probe_tool")
    target = plugin
    if unrelated:
        target = tmp_path / "plugins" / "__checkout__" / "other-plugin"
        _write_tool_plugin(target, "other-plugin", "unrelated_tool")
    (plugin.parent / "remove-probe").symlink_to(target, target_is_directory=True)
    new_chat_tools = _start_gateway(tmp_path, monkeypatch, [activation], disabled=["group/remove-probe"])
    assert "removed_probe_tool" in new_chat_tools()
    assert get_plugin_manager()._plugins["group/a-backup"].enabled
    assert not get_plugin_manager()._plugins["group/remove-probe"].enabled

    assert _remove("group/remove-probe")["result"]["ok"]
    assert "removed_probe_tool" in new_chat_tools()
    assert load_config()["plugins"]["enabled"] == [activation]
    discover_plugins(force=True)
    assert "removed_probe_tool" in new_chat_tools()


@pytest.mark.parametrize("blocked", [True, False], ids=["disabled-by-name", "enabled-by-name"])
@pytest.mark.parametrize("isolation", ["in-process", "host"])
def test_remove_directory_keeps_a_siblings_manifest_name(tmp_path, monkeypatch, blocked, isolation):
    from hermes_cli.config import load_config
    from hermes_cli.plugins import discover_plugins
    from tools.registry import registry

    group = tmp_path / "plugins" / "group"
    _write_tool_plugin(group / "a-backup", "remove-probe", "removed_probe_tool")
    _write_tool_plugin(group / "remove-probe", "other-plugin", "unrelated_tool")
    enabled = ["group/a-backup"] if blocked else ["remove-probe"]
    disabled = ["remove-probe"] if blocked else []
    chat = _start_gateway(tmp_path, monkeypatch, enabled, disabled=[*disabled, "group/remove-probe"],
                          isolation=isolation)
    assert ("removed_probe_tool" in chat()) is not blocked

    assert _remove("group/remove-probe")["result"]["ok"]
    assert ("removed_probe_tool" in chat()) is not blocked
    saved = load_config()["plugins"]
    assert saved["enabled"] == enabled
    assert saved["disabled"] == disabled
    discover_plugins(force=True)
    assert ("removed_probe_tool" in chat()) is not blocked
    entry = registry.get_entry("removed_probe_tool")
    if blocked:
        assert entry is None
    else:
        assert entry.handler({}) == "{}"


@pytest.mark.parametrize("linked", [False, True], ids=["directory", "symlink"])
def test_remove_keeps_an_entry_points_activation_and_grants(tmp_path, monkeypatch, linked):
    from hermes_cli import plugins
    from hermes_cli.config import load_config, save_config

    _write_tool_plugin(tmp_path / "installed_probe", "keep-probe", "kept_probe_tool")
    metadata = tmp_path / "installed_probe-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: installed-probe\nVersion: 1.0\n", encoding="utf-8")
    (metadata / "entry_points.txt").write_text("[hermes_agent.plugins]\nkeep-probe = installed_probe\n",
                                              encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    root = tmp_path / "plugins"
    child = root / "group" / "remove-probe"
    target = root / "__checkout__" if linked else child
    _write_tool_plugin(target, "keep-probe", "removed_probe_tool")
    if linked:
        child.parent.mkdir()
        child.symlink_to(target, target_is_directory=True)
    chat = _start_gateway(tmp_path, monkeypatch, ["keep-probe"], disabled=["group/remove-probe"])
    assert "kept_probe_tool" in chat()
    config = load_config()
    grant = {"allow_tool_override": True}
    config["plugins"]["entries"] = {"keep-probe": grant}
    save_config(config)

    assert _remove("group/remove-probe")["result"]["ok"]
    saved = load_config()["plugins"]
    assert saved["enabled"] == ["keep-probe"]
    assert saved["entries"]["keep-probe"] == grant
    plugins.discover_plugins(force=True)
    assert "kept_probe_tool" in chat()


@pytest.mark.parametrize("layout", ["directory", "category-link", "plugin-link"])
@pytest.mark.parametrize("blocked", [True, False], ids=["opted-out", "automatic"])
def test_remove_override_respects_bundled_backend_opt_out(tmp_path, monkeypatch, layout, blocked):
    from hermes_cli import plugins
    from hermes_cli.config import load_config
    from tools.registry import registry

    bundled = tmp_path / "bundled"
    backend = bundled / "web" / "example"
    _write_tool_plugin(backend, "keep-probe", "kept_probe_tool")
    with (backend / "plugin.yaml").open("a", encoding="utf-8") as manifest:
        manifest.write("kind: backend\n")
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: bundled)
    disabled = ["web/example"] if blocked else []
    _start_gateway(tmp_path, monkeypatch, [], disabled=disabled)
    assert (registry.get_entry("kept_probe_tool") is None) is blocked

    root = tmp_path / "plugins"
    override = root / ("web" if layout == "directory" else "__checkout__") / "example"
    _write_tool_plugin(override, "remove-probe", "removed_probe_tool")
    if layout == "category-link":
        (root / "web").symlink_to(override.parent, target_is_directory=True)
    elif layout == "plugin-link":
        (root / "web").mkdir(exist_ok=True)
        (root / "web" / "example").symlink_to(override, target_is_directory=True)
    plugins.discover_plugins(force=True)
    assert plugins.get_plugin_manager()._plugins["web/example"].manifest.source == "user"
    assert registry.get_entry("kept_probe_tool") is None

    assert _remove("web" if layout == "category-link" else "web/example")["result"]["ok"]
    assert load_config()["plugins"]["disabled"] == disabled
    plugins.discover_plugins(force=True)
    assert plugins.get_plugin_manager()._plugins["web/example"].manifest.source == "bundled"
    assert (registry.get_entry("kept_probe_tool") is None) is blocked


@pytest.mark.parametrize("alias, separate", [
    ("remove-probe", False), ("z-alias", False), ("z-alias", True),
])
def test_unlink_flat_plugin_does_not_transfer_activation_to_a_nested_copy(tmp_path, monkeypatch, alias, separate):
    from hermes_cli.config import load_config
    from hermes_cli.plugins import discover_plugins, get_plugin_manager

    plugins = tmp_path / "plugins"
    backup = plugins / "group" / "a-backup"
    _write_tool_plugin(backup, "remove-probe", "backup_probe_tool" if separate else "removed_probe_tool")
    target = backup
    if separate:
        target = plugins / "__checkout__" / "remove-probe"
        _write_tool_plugin(target, "remove-probe", "removed_probe_tool")
    (plugins / alias).symlink_to(target, target_is_directory=True)
    new_chat_tools = _start_gateway(tmp_path, monkeypatch, ["remove-probe"])
    assert "removed_probe_tool" in new_chat_tools()
    assert not get_plugin_manager()._plugins["group/a-backup"].enabled

    assert _remove(alias)["result"]["ok"]
    assert load_config()["plugins"]["enabled"] == []
    discover_plugins(force=True)
    assert not get_plugin_manager()._plugins["group/a-backup"].enabled
    assert {"removed_probe_tool", "backup_probe_tool"}.isdisjoint(new_chat_tools())


@pytest.mark.parametrize("shared", [True, False], ids=["shared-home", "separate-project"])
def test_remove_unloads_only_a_project_plugin_in_the_removed_tree(tmp_path, monkeypatch, shared):
    from hermes_cli.plugins import get_plugin_manager

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    project = tmp_path / ".hermes"
    home = project if shared else tmp_path / "home"
    _write_tool_plugin(project / "plugins" / "remove-probe", "remove-probe", "removed_probe_tool")
    if not shared:
        _write_tool_plugin(home / "plugins" / "remove-probe", "remove-probe", "user_probe_tool")
    new_chat_tools = _start_gateway(home, monkeypatch, ["remove-probe"])
    assert "removed_probe_tool" in new_chat_tools()
    assert get_plugin_manager()._plugins["remove-probe"].manifest.source == "project"

    assert _remove("remove-probe")["result"]["ok"]
    assert ("removed_probe_tool" in new_chat_tools()) is not shared


def test_remove_keeps_live_target_on_alias_unlink_and_metadata_failure(plugins_home, monkeypatch):
    from hermes_cli import plugins_cmd
    from hermes_cli.config import load_config, save_config
    from hermes_cli.plugins import discover_plugins
    from tools.registry import registry

    plugin = plugins_home / "plugins" / "demo-plugin"
    _write_tool_plugin(plugin, "demo-plugin", "demo_probe_tool")
    config = load_config()
    config["plugins"]["enabled"] = ["demo-plugin"]
    save_config(config)
    discover_plugins(force=True)
    tool = registry.get_entry("demo_probe_tool")
    assert tool is not None

    alias = plugin.parent / "dev-alias"
    alias.symlink_to(plugin, target_is_directory=True)
    assert _remove(alias.name)["result"]["ok"]
    assert not alias.is_symlink()
    assert registry.get_entry("demo_probe_tool") is tool

    def fail_update(*args, **kwargs):
        raise OSError("metadata write failed")

    monkeypatch.setattr(plugins_cmd, "_update_install_record", fail_update)
    assert "error" in _remove(plugin.name)
    assert (plugin / "plugin.yaml").is_file()
    assert registry.get_entry("demo_probe_tool") is tool
