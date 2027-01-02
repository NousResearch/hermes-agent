"""``plugins remove`` (CLI, dashboard, ``plugins.manage`` RPC) leaves no config residue and never
follows a symlink (#54336, plugin-scan L2-F1/F2/F5).

Real removal core against a temp HERMES_HOME; the RPC path goes through ``tui_gateway.server``.
"""

from __future__ import annotations

import json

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


@pytest.mark.parametrize("layout", ["plugin", "category", "plugin-link", "category-link"])
@pytest.mark.parametrize(
    ("web", "expected"),
    [
        ({"backend": "exa", "search_backend": " Test-Web ", "extract_backend": "test-extract"},
         {"backend": "exa"}),
        ({"backend": "test-web", "search_backend": "exa", "extract_backend": "test-extract"},
         {"search_backend": "exa"}),
        ({"backend": "${TEST_WEB_BACKEND}", "extract_backend": "${TEST_WEB_BACKEND}"}, {}),
    ],
)
def test_remove_clears_only_disappearing_web_selections(home, monkeypatch, layout, web, expected):
    from tools.tool_backend_helpers import read_web_capability_selection

    monkeypatch.setenv("TEST_WEB_BACKEND", "test-web")
    monkeypatch.setenv("KEEP_VALUE", "kept")
    plugins = home / "plugins"
    linked = layout.endswith("-link")
    rel = "__checkouts__/web-plugin" if linked else "web-plugin"
    if layout.startswith("category"):
        _write_plugin(plugins, f"{rel}/search", "search", "provides_web_providers: [test-web]\n")
        _write_plugin(plugins, f"{rel}/extract", "extract", "provides_web_providers: [test-extract]\n")
    else:
        _write_plugin(plugins, rel, "web-plugin", "provides_web_providers: [test-web, test-extract]\n")
    if linked:
        (plugins / "web-plugin").symlink_to(plugins / rel, target_is_directory=True)
    (home / "config.yaml").write_text(yaml.safe_dump({
        "web": {**web, "keyless_fallback": False}, "other_setting": {"keep": "${KEEP_VALUE}"},
    }), encoding="utf-8")

    assert plugins_cmd.dashboard_remove_user_plugin("web-plugin")["ok"]

    assert not (plugins / "web-plugin").exists()
    assert (plugins / rel).exists() is linked
    assert _config(home)["web"] == {**expected, "keyless_fallback": False}
    assert _config(home)["other_setting"] == {"keep": "${KEEP_VALUE}"}
    assert read_web_capability_selection("search") == expected.get("search_backend", expected.get("backend"))
    assert read_web_capability_selection("extract") == expected.get("extract_backend", expected.get("backend"))


@pytest.mark.parametrize("survivor", [None, "copy", "disabled", "link", "registered", "nous"])
@pytest.mark.parametrize("pin", ["probe-web", "${TEST_WEB_BACKEND}"])
def test_remove_routes_web_search_to_a_surviving_provider(home, monkeypatch, survivor, pin):
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from tools.web_tools import web_search_tool

    plugins = home / "plugins"
    provider = "nous" if survivor == "nous" else "probe-web"
    monkeypatch.setenv("TEST_WEB_BACKEND", provider)
    pin = provider if pin == "probe-web" else pin
    target = _write_web_plugin(plugins, "probe", "probe", provider)
    _write_web_plugin(plugins, "safe-other", "safe-other", "safe-web")
    removed = "probe"
    enabled = ["probe", "safe-other"]
    plugin_config = {"enabled": enabled}
    if survivor in {"copy", "disabled", "registered"}:
        _write_web_plugin(plugins, "alternative", "alternative", provider, declare=survivor != "registered")
        if survivor == "disabled":
            plugin_config["disabled"] = ["alternative"]
        else:
            enabled.append("alternative")
    elif survivor == "link":
        removed = "alias"
        (plugins / removed).symlink_to(target, target_is_directory=True)
    web = {"backend": "safe-web", "search_backend": pin, "extract_backend": "${KEEP_BACKEND}",
           "keyless_fallback": False}
    monkeypatch.setenv("KEEP_BACKEND", "safe-web")
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": plugin_config, "web": web}),
                                      encoding="utf-8")
    manager = get_plugin_manager()
    try:
        discover_plugins()
        assert plugins_cmd.dashboard_remove_user_plugin(removed)["ok"]
        expected = web if survivor else {key: value for key, value in web.items() if key != "search_backend"}
        assert _config(home)["web"] == expected
        if survivor == "disabled":
            assert _config(home)["plugins"]["disabled"] == ["alternative"]
        elif survivor != "nous":
            expected_provider = provider if survivor else "safe-web"
            assert json.loads(web_search_tool("after uninstall"))["source"] == expected_provider
    finally:
        manager.unload()
