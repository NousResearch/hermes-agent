"""``plugins remove`` (CLI, dashboard, ``plugins.manage`` RPC) leaves no config residue and never
follows a symlink (#54336, plugin-scan L2-F1/F2/F5).

Real removal core against a temp HERMES_HOME; the RPC path goes through ``tui_gateway.server``.
"""

from __future__ import annotations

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


@pytest.mark.parametrize(("removed", "alias", "linked"), [
    ("z-alias", "sharedstore", False),
    ("z-alias", "external_store_package", False),
    ("z-alias", "external_store_package", True),
    ("group", "sharedstore", False),
])
def test_remove_preserves_the_memory_package_opt_out(home, monkeypatch, removed, alias, linked):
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
    if removed == "group":
        _write_plugin(plugins, "group/third", alias)
        _write_plugin(plugins, "group/second", "second")
    else:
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
