"""``plugins remove`` (CLI, dashboard, ``plugins.manage`` RPC) leaves no config residue and never
follows a symlink (#54336, plugin-scan L2-F1/F2/F5).

Real removal core against a temp HERMES_HOME; the RPC path goes through ``tui_gateway.server``.
"""

from __future__ import annotations

import json
import os
import sys

import pytest
import hermes_yaml as yaml

from hermes_cli import plugins_cmd
from tui_gateway import server


def _write_plugin(root, rel, name, extra=""):
    d = root / rel
    d.mkdir(parents=True)
    (d / "plugin.yaml").write_text(f"name: {name}\nversion: '1.0'\n{extra}", encoding="utf-8")
    (d / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    return d


@pytest.fixture
def home(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes-home"
    (hermes_home / "plugins").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    return hermes_home


def _config(home):
    return yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8")) or {}


def _write_web_plugin(root, rel, name, provider, *, declare=True):
    extra = "kind: backend\n"
    if declare:
        extra += f"provides_web_providers: [{provider}]\n"
    plugin = _write_plugin(root, rel, name, extra)
    (plugin / "__init__.py").write_text(
        "from agent.web_search_provider import WebSearchProvider\n\n"
        "class LocalProvider(WebSearchProvider):\n"
        f"    name = {provider!r}\n"
        f"    display_name = {provider!r}\n"
        "    def is_available(self):\n"
        "        return True\n"
        "    def search(self, query, limit=5):\n"
        "        return {'success': True, 'source': self.name, 'data': {'web': []}}\n\n"
        "def register(ctx):\n"
        "    ctx.register_web_search_provider(LocalProvider())\n",
        encoding="utf-8",
    )
    return plugin


def _register_store(home, monkeypatch, module):
    site = home / "site"
    info = site / "external_store-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Name: external-store\nVersion: 1.0\n", encoding="utf-8")
    (info / "entry_points.txt").write_text(
        f"[hermes_agent.memory_providers]\nsharedstore = {module}:Store\n", encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(site))
    return site


def _install_memory_entry_point(home, monkeypatch, source, *, archived):
    from zipfile import ZipFile

    # A pip provider can live in a single module, with no package directory.
    site = _register_store(home, monkeypatch, "external_store_probe")
    if archived:
        source = site / "provider.zip"
        with ZipFile(source, "w") as archive:
            archive.writestr("external_store_probe.py", "class Store: pass\n")
    else:
        source.mkdir(exist_ok=True)
        (source / "external_store_probe.py").write_text("class Store: pass\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(source))


@pytest.mark.parametrize(("removed", "installation", "cleared"), [
    ("z-alias", "external", False),
    ("z-alias", "archive", False),
    ("group", "external", False),
    ("sharedstore", "directory", True),
    ("sharedstore", "editable", True),
])
def test_remove_checks_who_provides_the_selected_memory_backend(home, monkeypatch, removed, installation, cleared):
    from plugins.memory import find_provider_dir, find_provider_entry_point

    plugins = home / "plugins"
    source = plugins / "sharedstore" if installation == "editable" else home / "site"
    _install_memory_entry_point(home, monkeypatch, source, archived=installation == "archive")
    enabled = ["sharedstore"]
    if removed == "z-alias":
        target = _write_plugin(plugins, "__checkout__/sharedstore", "sharedstore",
                               "kind: backend\nprovides_web_providers: [probe-web]\n")
        (plugins / removed).symlink_to(target, target_is_directory=True)
    elif removed == "group":
        _write_plugin(plugins, "group/third", "sharedstore")
        _write_plugin(plugins, "group/second", "second")
        enabled = ["group/second"]
    elif installation == "editable":
        # The distribution metadata survives, but its module goes with the category.
        _write_plugin(plugins, "sharedstore/second", "second")
        enabled = ["sharedstore/second"]
    else:
        # Removing the selected directory must not switch memory to the pip provider.
        owner = _write_plugin(plugins, "sharedstore", "sharedstore", "kind: exclusive\n")
        (owner / "__init__.py").write_text(
            "from agent.memory_provider import MemoryProvider\nclass Store(MemoryProvider): pass\n",
            encoding="utf-8",
        )
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"enabled": enabled}, "memory": {"provider": "sharedstore"},
    }), encoding="utf-8")
    assert find_provider_entry_point("sharedstore") is not None
    assert (find_provider_dir("sharedstore") is not None) == (installation == "directory")

    result = plugins_cmd.dashboard_remove_user_plugin(removed)

    assert result["ok"] and not (plugins / removed).exists()
    assert result.get("cleared_memory_provider", False) is cleared
    assert _config(home)["memory"]["provider"] == ("" if cleared else "sharedstore")
    assert find_provider_entry_point("sharedstore") is not None


@pytest.mark.parametrize(("alias", "linked"), [
    ("sharedstore", False),
    ("external_store_package", False),
    ("external_store_package", True),
])
def test_remove_preserves_the_memory_package_opt_out(home, monkeypatch, alias, linked):
    from plugins.memory import find_provider_dir, load_memory_provider

    package = _register_store(home, monkeypatch, "external_store_package") / "external_store_package"
    if linked:
        (home / "checkout").mkdir()
        package.symlink_to(home / "checkout", target_is_directory=True)
    else:
        package.mkdir()
    (package / "__init__.py").write_text(
        "from agent.memory_provider import MemoryProvider\n"
        "class Store(MemoryProvider):\n"
        "    name = 'sharedstore'\n"
        "    def initialize(self, session_id, **kwargs): pass\n"
        "    def is_available(self): return True\n"
        "    def get_tool_schemas(self): return []\n",
        encoding="utf-8",
    )
    plugins = home / "plugins"
    removed = "z-alias"
    target = _write_plugin(plugins, f"__checkout__/{alias}", alias,
                           "kind: backend\nprovides_web_providers: [probe-web]\n")
    (plugins / removed).symlink_to(target, target_is_directory=True)
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"disabled": [alias], "isolation": "in-process"},
        "memory": {"provider": "sharedstore"},
    }), encoding="utf-8")
    assert find_provider_dir("sharedstore") == package
    assert load_memory_provider("sharedstore", register_skills=False) is None

    assert plugins_cmd.dashboard_remove_user_plugin(removed)["ok"]
    assert not (plugins / removed).exists()

    config = _config(home)
    assert config["memory"]["provider"] == "sharedstore"
    assert config["plugins"]["disabled"] == [alias]
    assert load_memory_provider("sharedstore", register_skills=False) is None


@pytest.mark.parametrize("installation", ["external", "editable", "shadowed"])
def test_remove_tracks_the_module_inside_a_namespace_package(home, monkeypatch, installation):
    from plugins.memory import find_provider_entry_point

    group = home / "plugins/sharedstore"
    _write_plugin(home / "plugins", "sharedstore/second", "second")
    site = _register_store(home, monkeypatch, "store_parts.backend")
    # A namespace has no __init__.py. The metadata and a second copy can
    # survive removal even when the selected module belongs to the category.
    roots = {"external": [site], "editable": [group], "shadowed": [site, group]}
    for root in roots[installation]:
        namespace = root / "store_parts"
        namespace.mkdir()
        (namespace / "backend.py").write_text(
            "raise AssertionError('removal must not import the provider')\n", encoding="utf-8",
        )
    monkeypatch.syspath_prepend(str(group))
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"enabled": ["sharedstore/second"]}, "memory": {"provider": "sharedstore"},
    }), encoding="utf-8")

    result = plugins_cmd.dashboard_remove_user_plugin("sharedstore")

    assert result["ok"] and not group.exists()
    assert find_provider_entry_point("sharedstore") is not None
    assert result.get("cleared_memory_provider", False) is (installation != "external")
    assert _config(home)["memory"]["provider"] == ("sharedstore" if installation == "external" else "")


def test_remove_forgets_every_config_trace_and_resets_the_memory_provider(home):
    """After an uninstall, plugins.enabled/disabled/entries no longer name the plugin (a reinstall
    must start from the "Enable now?" decision) and a ``memory.provider`` pointing at it is reset —
    otherwise the next agent init re-clones the provider from the catalog, undoing the uninstall."""
    _write_plugin(home / "plugins", "fakemem", "fakemem", "kind: exclusive\n")
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"enabled": ["fakemem", "keep-me"], "disabled": ["other"],
                    "entries": {"fakemem": {"allow_tool_override": True}, "keep-me": {}}},
        "memory": {"provider": "fakemem"},
    }), encoding="utf-8")

    resp = server.handle_request({"id": "1", "method": "plugins.manage",
                                  "params": {"action": "remove", "name": "fakemem"}})

    assert resp["result"] == {"ok": True, "name": "fakemem", "cleared_memory_provider": True}
    assert not (home / "plugins" / "fakemem").exists()
    cfg = _config(home)
    assert cfg["plugins"]["enabled"] == ["keep-me"] and cfg["plugins"]["disabled"] == ["other"]
    assert cfg["plugins"]["entries"] == {"keep-me": {}}
    assert not cfg["memory"]["provider"]


def test_remove_clears_the_toolset_of_a_plugin_without_provides_tools(home):
    """``remove`` drops the plugin's toolset from a saved ``platform_toolsets`` list even when
    plugin.yaml never declared ``provides_tools``; otherwise ``hermes config check`` warns about an
    unknown toolset forever."""
    from tools.registry import registry

    d = _write_plugin(home / "plugins", "zznodecl", "zznodecl")
    (d / "__init__.py").write_text(
        "def register(ctx):\n"
        "    ctx.register_tool(name='zznodecl_tool', toolset='zznodecl_ts', handler=lambda args, **kw: '{}',\n"
        "                      schema={'name': 'zznodecl_tool', 'description': 'probe',\n"
        "                              'parameters': {'type': 'object', 'properties': {}}})\n",
        encoding="utf-8")
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"enabled": ["zznodecl"]},
        "platform_toolsets": {"cli": ["hermes-cli", "zznodecl_ts"], "telegram": ["hermes-telegram"]},
    }), encoding="utf-8")
    try:
        assert plugins_cmd.dashboard_remove_user_plugin("zznodecl")["ok"] is True
    finally:
        registry.deregister("zznodecl_tool")

    assert _config(home)["platform_toolsets"] == {"cli": ["hermes-cli"], "telegram": ["hermes-telegram"]}


def test_remove_of_a_symlink_inside_the_plugins_dir_unlinks_only_the_link(home):
    """A dev alias pointing at a sibling install resolves INSIDE the plugins dir, so the containment
    check passes; removing the alias must not delete the sibling (or its install metadata)."""
    victim = _write_plugin(home / "plugins", "victim", "victim")
    (home / "plugins" / "alias").symlink_to(victim, target_is_directory=True)
    (home / "plugins" / ".install-metadata.json").write_text('{"victim": {"pinned_sha": "%s"}}' % ("a" * 40),
                                                             encoding="utf-8")
    (home / "config.yaml").write_text("plugins:\n  enabled: [victim]\n", encoding="utf-8")

    result = plugins_cmd.dashboard_remove_user_plugin("alias")

    assert result == {"ok": True, "name": "alias"}
    assert not (home / "plugins" / "alias").is_symlink()
    assert (victim / "plugin.yaml").exists()
    assert "victim" in (home / "plugins" / ".install-metadata.json").read_text(encoding="utf-8")
    assert _config(home)["plugins"]["enabled"] == ["victim"]


@pytest.mark.parametrize("layout", ["plugin", "category", "plugin-link", "category-link"])
@pytest.mark.parametrize(
    ("web", "expected"),
    [
        ({"backend": "exa", "search_backend": " Test-Web ", "extract_backend": "test-extract"},
         {"backend": "exa"}),
        ({"backend": "test-web", "search_backend": "exa", "extract_backend": "test-extract"},
         {"search_backend": "exa"}),
        ({"backend": "${TEST_WEB_BACKEND}", "search_backend": "exa", "extract_backend": "${TEST_WEB_BACKEND}"},
         {"search_backend": "exa"}),
    ],
    ids=["capability-pins", "shared-and-extract", "env-shared-and-extract"],
)
def test_remove_clears_only_selections_for_disappearing_web_providers(home, monkeypatch, layout, web, expected):
    monkeypatch.setenv("TEST_WEB_BACKEND", "test-web")
    _check_web_removal(home, layout, web, expected)


def _check_web_removal(home, layout, web, expected):
    from tools.tool_backend_helpers import read_web_capability_selection

    plugins = home / "plugins"
    linked = layout.endswith("-link")
    category = layout.startswith("category")
    # Discovery skips the checkout container, so a link is the only installed path.
    rel = "__checkouts__/web-plugin" if linked else "web-plugin"
    if category:
        _write_plugin(plugins, f"{rel}/search", "search",
                      "kind: backend\nprovides_web_providers: [test-web]\n")
        _write_plugin(plugins, f"{rel}/extract", "extract",
                      "kind: backend\nprovides_web_providers: [test-extract]\n")
    else:
        _write_plugin(plugins, rel, "web-plugin",
                      "kind: backend\nprovides_web_providers: [test-web, test-extract]\n")
    if linked:
        (plugins / "web-plugin").symlink_to(plugins / rel, target_is_directory=True)
    (home / "config.yaml").write_text(yaml.safe_dump({
        "web": {**web, "keyless_fallback": False}, "other_setting": {"keep": "value"},
    }), encoding="utf-8")

    assert plugins_cmd.dashboard_remove_user_plugin("web-plugin")["ok"] is True

    assert not (plugins / "web-plugin").exists()
    assert (plugins / rel).exists() is linked
    assert read_web_capability_selection("search") == expected.get("search_backend", expected.get("backend"))
    assert read_web_capability_selection("extract") == expected.get("extract_backend", expected.get("backend"))
    cfg = _config(home)
    assert cfg["web"] == {**expected, "keyless_fallback": False}
    assert cfg["other_setting"] == {"keep": "value"}


@pytest.mark.parametrize("remaining", ["other-plugin", "sibling-link", "bundled", "project", "nous"])
def test_remove_preserves_web_selections_for_remaining_providers(home, tmp_path, monkeypatch, remaining):
    from hermes_cli import plugins as plugin_runtime
    from tools.tool_backend_helpers import read_web_capability_selection

    plugins = home / "plugins"
    provider = "nous" if remaining == "nous" else "test-web"
    manifest = f"kind: backend\nprovides_web_providers: [{provider}]\n"
    target = _write_plugin(plugins, "web-plugin", "web-plugin", manifest)
    name = "web-plugin"
    if remaining == "sibling-link":
        name = "alias"
        (plugins / name).symlink_to(target, target_is_directory=True)
    elif remaining != "nous":
        root, other = plugins, "other-plugin"
        if remaining == "bundled":
            root, other = tmp_path / "bundled", "web-plugin"
            monkeypatch.setattr(plugin_runtime, "get_bundled_plugins_dir", lambda: root)
        elif remaining == "project":
            root = tmp_path / ".hermes" / "plugins"
            monkeypatch.chdir(tmp_path)
            monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
        _write_plugin(root, other, other, manifest)
    web = dict.fromkeys(("backend", "search_backend", "extract_backend"), provider)
    config = {"web": {**web, "keyless_fallback": False}}
    if remaining == "other-plugin":
        config["plugins"] = {"enabled": [], "disabled": ["other-plugin"]}
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    assert plugins_cmd.dashboard_remove_user_plugin(name)["ok"] is True

    assert _config(home)["web"] == {**web, "keyless_fallback": False}
    assert read_web_capability_selection("search") == provider
    assert read_web_capability_selection("extract") == provider
    if remaining == "other-plugin":
        assert _config(home)["plugins"]["enabled"] == []
        assert _config(home)["plugins"]["disabled"] == ["other-plugin"]


@pytest.mark.parametrize("layout", ["unrelated-web-link", "linked-home"])
@pytest.mark.parametrize("interface", ["cli", "dashboard", "rpc"])
def test_unlink_plain_plugin_does_not_discover_unrelated_enabled_plugins(
    home, monkeypatch, layout, interface,
):
    _check_plain_alias_removal(home, monkeypatch, layout, interface)


def _check_plain_alias_removal(home, monkeypatch, layout, interface):
    from hermes_cli.plugins import get_plugin_manager

    plugins = home / "plugins"
    victim = _write_plugin(plugins, "victim", "victim")
    (plugins / "alias").symlink_to(victim, target_is_directory=True)
    rel = "__checkouts__/other-web" if layout == "unrelated-web-link" else "other-web"
    web_plugin = _write_web_plugin(plugins, rel, "other-web", "other-web")
    if layout == "unrelated-web-link":
        (plugins / "other-web").symlink_to(web_plugin, target_is_directory=True)
    marker = home / "registered"
    enabled = _write_plugin(plugins, "enabled-probe", "enabled-probe")
    (enabled / "__init__.py").write_text(
        "from pathlib import Path\n\n"
        "def register(ctx):\n"
        f"    Path({str(marker)!r}).write_text('registered', encoding='utf-8')\n",
        encoding="utf-8",
    )
    activation = {"enabled": ["enabled-probe"], "disabled": ["other-web"]}
    web = {"search_backend": "other-web"}
    (home / "config.yaml").write_text(
        yaml.safe_dump({"plugins": activation, "web": web}), encoding="utf-8")
    if layout == "linked-home":
        linked_home = home.parent / "linked-home"
        linked_home.symlink_to(home, target_is_directory=True)
        monkeypatch.setenv("HERMES_HOME", str(linked_home))
    manager = get_plugin_manager()
    try:
        assert not manager._discovered
        assert not manager._plugins
        if interface == "rpc":
            response = server.handle_request({"id": "unlink", "method": "plugins.manage",
                                              "params": {"action": "remove", "name": "alias"}})
            assert response["result"]["ok"] is True
        elif interface == "dashboard":
            assert plugins_cmd.dashboard_remove_user_plugin("alias")["ok"] is True
        else:
            plugins_cmd.cmd_remove("alias")

        assert not (plugins / "alias").is_symlink()
        assert victim.is_dir()
        assert web_plugin.is_dir()
        assert not marker.exists()
        assert not manager._discovered
        assert get_plugin_manager() is manager
        assert _config(home)["plugins"] == activation
        assert _config(home)["web"] == web
    finally:
        manager.unload()


def _use_double_root(home, monkeypatch, layout):
    def double_root(path):
        return type(path)("//", *path.parts[1:])

    if layout == "home":
        monkeypatch.setenv("HERMES_HOME", str(double_root(home)))
    elif layout == "home-link":
        linked_home = home.parent / "linked-home"
        linked_home.symlink_to(double_root(home), target_is_directory=True)
        monkeypatch.setenv("HERMES_HOME", str(linked_home))
    else:
        plugins = home / "plugins"
        storage = home.parent / "plugin-storage"
        plugins.rename(storage)
        plugins.symlink_to(double_root(storage), target_is_directory=True)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("layout", ["home", "home-link", "plugins-link"])
@pytest.mark.parametrize("install", ["plugin", "plugin-link"])
def test_remove_clears_web_selections_through_a_double_root(home, monkeypatch, layout, install):
    _use_double_root(home, monkeypatch, layout)
    web = {"backend": "exa", "search_backend": "test-web", "extract_backend": "test-extract"}
    _check_web_removal(home, install, web, {"backend": "exa"})


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("layout", ["home", "home-link", "plugins-link"])
def test_unlink_plain_alias_through_a_double_root_does_not_discover_plugins(home, monkeypatch, layout):
    _use_double_root(home, monkeypatch, layout)
    _check_plain_alias_removal(home, monkeypatch, "plain", "dashboard")


def test_web_path_traversal_tolerates_a_link_disappearing_before_readlink(home, monkeypatch):
    from hermes_cli.plugins_cmd_remove import _path_traverses

    plugins = home / "plugins"
    target = _write_plugin(plugins, "target", "target")
    alias = plugins / "alias"
    alias.symlink_to(target, target_is_directory=True)
    alias_entry = alias.parent.resolve() / alias.name
    path_type = type(alias)
    readlink = path_type.readlink

    def remove_before_readlink(path):
        if path == alias_entry:
            path.unlink()
        return readlink(path)

    monkeypatch.setattr(path_type, "readlink", remove_before_readlink)

    assert not _path_traverses(alias, plugins.resolve() / "unrelated", {})
    assert not alias.is_symlink()
    assert target.is_dir()


@pytest.mark.parametrize("owner", ["entrypoint", "native-without-declarations"])
@pytest.mark.parametrize("preloaded", [False, True], ids=["fresh-cli", "already-discovered"])
def test_remove_disabled_duplicate_preserves_another_plugins_registered_web_provider(
    home, tmp_path, monkeypatch, owner, preloaded,
):
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from tools.web_tools import web_search_tool

    plugins = home / "plugins"
    _write_web_plugin(plugins, "probe", "probe", "probe-web")
    _write_web_plugin(plugins, "safe-other", "safe-other", "safe-web")
    module_name = "uninstall_web_provider"
    if owner == "entrypoint":
        package = _write_web_plugin(tmp_path / "synthetic", module_name, "alternative", "probe-web")
        (package / "plugin.yaml").unlink()
        dist = package.parent / "uninstall_web_provider-1.0.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: uninstall-web-provider\nVersion: 1.0\n", encoding="utf-8")
        (dist / "entry_points.txt").write_text(
            f"[hermes_agent.plugins]\nalternative = {module_name}:register\n", encoding="utf-8")
        monkeypatch.syspath_prepend(str(package.parent))
    else:
        _write_web_plugin(plugins, "alternative", "alternative", "probe-web", declare=False)
    web = {"backend": "safe-web", "search_backend": "probe-web", "keyless_fallback": False}
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"enabled": ["alternative", "safe-other"], "disabled": ["probe"]},
        "web": web,
    }), encoding="utf-8")
    manager = get_plugin_manager()
    try:
        assert not manager._discovered
        if preloaded:
            discover_plugins()
            assert json.loads(web_search_tool("before removing disabled duplicate"))["source"] == "probe-web"

        assert plugins_cmd.dashboard_remove_user_plugin("probe")["ok"] is True

        assert _config(home)["web"] == web
        assert _config(home)["plugins"]["enabled"] == ["alternative", "safe-other"]
        assert _config(home)["plugins"]["disabled"] == []
        assert manager._plugins["alternative"].enabled
        assert manager._plugins["alternative"].manifest.source == (
            "entrypoint" if owner == "entrypoint" else "user")
        assert json.loads(web_search_tool("after removing disabled duplicate"))["source"] == "probe-web"
        discover_plugins(force=True)
        assert json.loads(web_search_tool("after rediscovering remaining provider"))["source"] == "probe-web"
    finally:
        manager.unload()
        if owner == "entrypoint":
            sys.modules.pop(module_name, None)


@pytest.mark.parametrize("preloaded", [False, True], ids=["fresh-cli", "already-discovered"])
@pytest.mark.parametrize("pin", ["probe-web", "${TEST_WEB_BACKEND}"], ids=["literal", "env-reference"])
def test_remove_category_link_preserves_provider_registered_through_the_direct_path(home, monkeypatch, preloaded, pin):
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from tools.web_tools import web_search_tool

    plugins = home / "plugins"
    group = plugins / "group"
    _write_web_plugin(plugins, "group/alt", "alt", "probe-web", declare=False)
    _write_web_plugin(plugins, "group/probe", "probe", "probe-web")
    _write_web_plugin(plugins, "safe-other", "safe-other", "safe-web")
    (plugins / "z-link").symlink_to(group, target_is_directory=True)
    monkeypatch.setenv("TEST_WEB_BACKEND", "probe-web")
    activation = {
        "enabled": ["group/alt", "safe-other"],
        "disabled": ["group/probe", "z-link/alt", "z-link/probe"],
    }
    web = {"backend": "safe-web", "search_backend": pin, "keyless_fallback": False}
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": activation, "web": web}), encoding="utf-8")
    manager = get_plugin_manager()
    try:
        assert not manager._discovered
        if preloaded:
            discover_plugins()
            assert json.loads(web_search_tool("before removing category alias"))["source"] == "probe-web"

        assert plugins_cmd.dashboard_remove_user_plugin("z-link")["ok"] is True

        assert not (plugins / "z-link").is_symlink()
        assert group.is_dir()
        assert _config(home)["web"] == web
        assert _config(home)["plugins"]["enabled"] == activation["enabled"]
        assert "group/probe" in _config(home)["plugins"]["disabled"]
        assert os.environ["TEST_WEB_BACKEND"] == "probe-web"
        assert json.loads(web_search_tool("after removing category alias"))["source"] == "probe-web"
        discover_plugins(force=True)
        assert json.loads(web_search_tool("after rediscovering direct provider"))["source"] == "probe-web"
    finally:
        manager.unload()


@pytest.mark.parametrize("preloaded", [False, True], ids=["fresh-cli", "already-discovered"])
@pytest.mark.parametrize("intermediate", ["probe", "__bridge__/probe"], ids=["scanned", "not-scanned"])
@pytest.mark.parametrize("pin", ["probe-web", "${TEST_WEB_BACKEND}"], ids=["literal", "env-reference"])
def test_remove_category_clears_provider_selection_when_an_intermediate_link_disappears(
    home, monkeypatch, preloaded, intermediate, pin,
):
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from tools.web_tools import web_search_tool

    plugins = home / "plugins"
    target = _write_web_plugin(plugins, "__checkouts__/probe", "probe", "probe-web")
    bridge = plugins / "group" / intermediate
    bridge.parent.mkdir(parents=True)
    bridge.symlink_to(target, target_is_directory=True)
    (plugins / "probe").symlink_to(bridge, target_is_directory=True)
    _write_web_plugin(plugins, "safe-other", "safe-other", "safe-web")
    monkeypatch.setenv("TEST_WEB_BACKEND", "probe-web")
    activation = {"enabled": ["probe", "safe-other"], "disabled": ["group/probe"]}
    web = {"backend": "safe-web", "search_backend": pin, "keyless_fallback": False}
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": activation, "web": web}), encoding="utf-8")
    manager = get_plugin_manager()
    try:
        assert not manager._discovered
        if preloaded:
            discover_plugins()
            assert json.loads(web_search_tool("before removing intermediate path"))["source"] == "probe-web"

        assert plugins_cmd.dashboard_remove_user_plugin("group")["ok"] is True

        assert not (plugins / "group").exists()
        assert (plugins / "probe").is_symlink()
        assert not (plugins / "probe").exists()
        assert target.is_dir()
        assert _config(home)["web"] == {key: value for key, value in web.items() if key != "search_backend"}
        assert os.environ["TEST_WEB_BACKEND"] == "probe-web"
        discover_plugins(force=True)
        assert json.loads(web_search_tool("after rediscovering the fallback provider"))["source"] == "safe-web"
    finally:
        manager.unload()


@pytest.mark.parametrize("layout", ["directory", "sole-link", "renamed-link"])
@pytest.mark.parametrize("explicit", [False, True], ids=["dormant-duplicate", "enabled-duplicate"])
@pytest.mark.parametrize("preloaded", [False, True], ids=["fresh-cli", "already-discovered"])
def test_remove_checks_duplicate_web_provider_against_final_activation(home, layout, explicit, preloaded):
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from tools.web_tools import web_search_tool

    plugins = home / "plugins"
    linked = layout != "directory"
    removed = "z-alias" if layout == "renamed-link" else "probe"
    target = _write_web_plugin(plugins, "__checkouts__/probe" if linked else "probe", "probe", "probe-web")
    if linked:
        (plugins / removed).symlink_to(target, target_is_directory=True)
    _write_web_plugin(plugins, "group/a-backup", "probe", "probe-web")
    _write_web_plugin(plugins, "safe-other", "safe-other", "safe-web")
    enabled = ["probe", "safe-other"]
    if explicit:
        enabled.append("group/a-backup")
    web = {"backend": "safe-web", "search_backend": "probe-web", "keyless_fallback": False}
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"enabled": enabled, "disabled": []}, "web": web,
    }), encoding="utf-8")
    manager = get_plugin_manager()
    try:
        assert not manager._discovered
        if preloaded:
            discover_plugins()
            assert manager._plugins["group/a-backup"].enabled is explicit
            assert json.loads(web_search_tool("before removing the provider owner"))["source"] == "probe-web"

        assert plugins_cmd.dashboard_remove_user_plugin(removed)["ok"] is True

        saved = _config(home)
        assert saved["plugins"]["enabled"] == sorted(set(enabled) - {"probe"})
        assert saved["plugins"]["disabled"] == []
        assert saved["web"] == (web if explicit else {
            key: value for key, value in web.items() if key != "search_backend"
        })
        assert not (plugins / removed).exists()
        assert target.exists() is linked
        expected = "probe-web" if explicit else "safe-web"
        assert json.loads(web_search_tool("after removing the provider owner"))["source"] == expected
        discover_plugins(force=True)
        assert manager._plugins["group/a-backup"].enabled is explicit
        assert json.loads(web_search_tool("after rediscovering the surviving plugins"))["source"] == expected
    finally:
        manager.unload()


@pytest.mark.parametrize("survivor", ["a-alias", "group/direct"])
def test_remove_renamed_web_link_preserves_a_surviving_installation(home, survivor):
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from tools.web_tools import web_search_tool

    plugins = home / "plugins"
    target = _write_web_plugin(plugins, "__checkouts__/probe", "probe", "probe-web")
    direct = plugins / survivor
    direct.parent.mkdir(parents=True, exist_ok=True)
    direct.symlink_to(target, target_is_directory=True)
    (plugins / "z-alias").symlink_to(target, target_is_directory=True)
    _write_web_plugin(plugins, "safe-other", "safe-other", "safe-web")
    survivor_key = "group/direct" if "/" in survivor else "probe"
    enabled = sorted({"probe", "safe-other", survivor_key})
    web = {"backend": "safe-web", "search_backend": "probe-web", "keyless_fallback": False}
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"enabled": enabled, "disabled": []}, "web": web,
    }), encoding="utf-8")
    manager = get_plugin_manager()
    try:
        assert plugins_cmd.dashboard_remove_user_plugin("z-alias")["ok"] is True

        assert _config(home)["plugins"]["enabled"] == sorted({survivor_key, "safe-other"})
        assert _config(home)["web"] == web
        assert direct.is_dir() and target.is_dir()
        assert not (plugins / "z-alias").is_symlink()
        assert json.loads(web_search_tool("after unlinking the renamed owner"))["source"] == "probe-web"
        discover_plugins(force=True)
        assert manager._plugins[survivor_key].enabled
        assert json.loads(web_search_tool("after rediscovering the surviving installation"))["source"] == "probe-web"
    finally:
        manager.unload()


@pytest.mark.parametrize("layout", ["directory", "sole-link", "linked-home", "indirect-link", "disabled-duplicate"])
@pytest.mark.parametrize("pin", ["probe-web", "${TEST_WEB_BACKEND}"], ids=["literal", "env-reference"])
def test_remove_clears_web_selection_despite_its_own_active_registration(home, monkeypatch, layout, pin):
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from tools.web_tools import web_search_tool

    plugins = home / "plugins"
    linked = layout in {"sole-link", "linked-home", "indirect-link"}
    rel = "__checkouts__/probe" if linked else "probe"
    target = _write_web_plugin(plugins, rel, "probe", "probe-web")
    if linked:
        (plugins / "probe").symlink_to(target, target_is_directory=True)
    if layout == "indirect-link":
        (plugins / "z-chain").symlink_to(plugins / "probe", target_is_directory=True)
    activation = {"enabled": ["probe", "safe-other"]}
    if layout == "disabled-duplicate":
        _write_web_plugin(plugins, "alternative", "alternative", "probe-web")
        activation["disabled"] = ["alternative"]
    _write_web_plugin(plugins, "safe-other", "safe-other", "safe-web")
    variables = {"TEST_WEB_BACKEND": "probe-web", "KEEP_WEB_BACKEND": "safe-web", "KEEP_VALUE": "kept"}
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    web = {"backend": "safe-web", "search_backend": pin,
           "extract_backend": "${KEEP_WEB_BACKEND}", "keyless_fallback": False}
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": activation,
        "web": web, "other_setting": {"keep": "${KEEP_VALUE}"},
    }), encoding="utf-8")
    manager = get_plugin_manager()
    try:
        discover_plugins()
        assert manager._plugins["probe"].enabled
        assert any(registration.kind == "web_search_provider" and registration.active
                   for registration in manager._ownership_ledger["probe"])
        if layout == "linked-home":
            alias = home.parent / "linked-home"
            alias.symlink_to(home, target_is_directory=True)
            monkeypatch.setenv("HERMES_HOME", str(alias))

        assert plugins_cmd.dashboard_remove_user_plugin("probe")["ok"] is True

        assert _config(home)["web"] == {key: value for key, value in web.items() if key != "search_backend"}
        assert _config(home)["other_setting"] == {"keep": "${KEEP_VALUE}"}
        assert {name: os.environ[name] for name in variables} == variables
        assert not (plugins / "probe").exists()
        assert target.exists() is linked
        if layout == "disabled-duplicate":
            assert _config(home)["plugins"]["disabled"] == ["alternative"]
            assert "alternative" not in _config(home)["plugins"]["enabled"]
        assert json.loads(web_search_tool("after removing the selected provider"))["source"] == "safe-web"
        discover_plugins(force=True)
        assert json.loads(web_search_tool("after rediscovering the fallback provider"))["source"] == "safe-web"
    finally:
        manager.unload()
