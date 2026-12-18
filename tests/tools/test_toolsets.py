"""Tests for toolsets.py — toolset resolution, validation, and composition."""

import logging
from types import SimpleNamespace

import pytest

import hermes_yaml as yaml
import tools.toolsets as toolsets_mod
from tools.registry import ToolRegistry
from tools.toolsets import (
    TOOLSETS,
    _get_platform_tools,
    get_toolset,
    resolve_toolset,
    get_all_toolsets,
    validate_toolset,
    create_custom_toolset,
    get_toolset_info,
)

def _dummy_handler(args, **kwargs):
    return "{}"

def _make_schema(name: str, description: str = "test tool"):
    return {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": {}},
    }

class TestGetToolset:

    def test_merges_registry_tools_into_builtin_toolset(self, monkeypatch):
        reg = ToolRegistry()
        reg.register(
            name="web_search_plus",
            toolset="web",
            schema=_make_schema("web_search_plus", "Plugin web search"),
            handler=_dummy_handler,
        )

        monkeypatch.setattr("tools.registry.registry", reg)

        ts = get_toolset("web")
        assert ts is not None
        assert {"web_search", "web_search_plus"} <= set(ts["tools"])

    def test_static_and_mcp_alias_with_same_name_are_merged(self, monkeypatch):
        # An MCP server named like a built-in toolset registers a bare alias to its
        # `mcp-<name>` toolset; the static entry must union those tools in (and keep
        # its own includes) instead of shadowing the server.
        TOOLSETS["_mergetest"] = {"description": "static", "tools": ["builtin_tool_a"], "includes": ["web"]}
        try:
            reg = ToolRegistry()
            reg.register(name="mcp__mergetest_call", toolset="mcp-_mergetest",
                         schema=_make_schema("mcp__mergetest_call", "Call"), handler=_dummy_handler)
            reg.register_toolset_alias("_mergetest", "mcp-_mergetest")
            monkeypatch.setattr("tools.registry.registry", reg)

            ts = get_toolset("_mergetest")
            assert {"builtin_tool_a", "mcp__mergetest_call"} <= set(ts["tools"])
            assert ts["includes"] == ["web"]
        finally:
            del TOOLSETS["_mergetest"]

class TestResolveToolset:

    def test_cycle_detection(self):
        # Create a cycle: A includes B, B includes A
        TOOLSETS["_cycle_a"] = {"description": "test", "tools": ["t1"], "includes": ["_cycle_b"]}
        TOOLSETS["_cycle_b"] = {"description": "test", "tools": ["t2"], "includes": ["_cycle_a"]}
        try:
            tools = resolve_toolset("_cycle_a")
            # Should not infinite loop — cycle is detected
            assert "t1" in tools
            assert "t2" in tools
        finally:
            del TOOLSETS["_cycle_a"]
            del TOOLSETS["_cycle_b"]

    def test_plugin_toolset_uses_registry_snapshot(self, monkeypatch):
        reg = ToolRegistry()
        reg.register(
            name="plugin_b",
            toolset="plugin_example",
            schema=_make_schema("plugin_b", "B"),
            handler=_dummy_handler,
        )
        reg.register(
            name="plugin_a",
            toolset="plugin_example",
            schema=_make_schema("plugin_a", "A"),
            handler=_dummy_handler,
        )

        monkeypatch.setattr("tools.registry.registry", reg)

        assert resolve_toolset("plugin_example") == ["plugin_a", "plugin_b"]

class TestValidateToolset:

    def test_invalid(self):
        assert validate_toolset("nonexistent") is False

    def test_mcp_alias_uses_live_registry(self, monkeypatch):
        reg = ToolRegistry()
        reg.register(
            name="mcp__dynserver__ping",
            toolset="mcp-dynserver",
            schema=_make_schema("mcp__dynserver__ping", "Ping"),
            handler=_dummy_handler,
        )
        reg.register_toolset_alias("dynserver", "mcp-dynserver")

        monkeypatch.setattr("tools.registry.registry", reg)

        assert validate_toolset("dynserver") is True
        assert validate_toolset("mcp-dynserver") is True
        assert "mcp__dynserver__ping" in resolve_toolset("dynserver")

class TestGetToolsetInfo:

    def test_composite(self):
        info = get_toolset_info("debugging")
        assert info["is_composite"] is True
        assert info["tool_count"] > len(info["direct_tools"])

class TestCreateCustomToolset:
    def test_runtime_creation(self):
        create_custom_toolset(
            name="_test_custom",
            description="Test toolset",
            tools=["web_search"],
            includes=["terminal"],
        )
        try:
            tools = resolve_toolset("_test_custom")
            assert "web_search" in tools
            assert "terminal" in tools
            assert validate_toolset("_test_custom") is True
        finally:
            del TOOLSETS["_test_custom"]

class TestRegistryOwnedToolsets:
    def test_registry_membership_is_live(self, monkeypatch):
        reg = ToolRegistry()
        reg.register(
            name="test_live_toolset_tool",
            toolset="test-live-toolset",
            schema=_make_schema("test_live_toolset_tool", "Live"),
            handler=_dummy_handler,
        )

        monkeypatch.setattr("tools.registry.registry", reg)

        assert validate_toolset("test-live-toolset") is True
        assert get_toolset("test-live-toolset")["tools"] == ["test_live_toolset_tool"]
        assert resolve_toolset("test-live-toolset") == ["test_live_toolset_tool"]

class TestToolsetConsistency:
    """Verify structural integrity of the built-in TOOLSETS dict."""

    def test_all_toolsets_have_required_keys(self):
        for name, ts in TOOLSETS.items():
            assert "description" in ts, f"{name} missing description"
            assert "tools" in ts, f"{name} missing tools"
            assert "includes" in ts, f"{name} missing includes"

    def test_importing_toolsets_gives_the_registry_the_core_tool_names(self):
        from tools.registry import registry
        assert registry.core_tool_names == frozenset(toolsets_mod._HERMES_CORE_TOOLS)

class TestPluginToolsets:
    def test_get_all_toolsets_includes_plugin_toolset(self, monkeypatch):
        reg = ToolRegistry()
        reg.register(
            name="plugin_tool",
            toolset="plugin_bundle",
            schema=_make_schema("plugin_tool", "Plugin tool"),
            handler=_dummy_handler,
        )

        monkeypatch.setattr("tools.registry.registry", reg)

        all_toolsets = get_all_toolsets()
        assert "plugin_bundle" in all_toolsets
        assert all_toolsets["plugin_bundle"]["tools"] == ["plugin_tool"]

class TestResolveToolsetIncludeRegistry:
    """include_registry flag exposes the static (pre-registry-merge) view used
    by platform reverse-mapping. Regression harness for issue #49622."""

    def test_include_registry_false_excludes_registry_tools(self):
        from tools.registry import discover_builtin_tools, registry
        discover_builtin_tools()

        # Register a tool into `terminal` at runtime, the way plugins and MCP
        # servers do, so the split is exercised on the mechanism rather than on
        # whichever built-in currently happens to live where.
        registry.register(
            name="__probe_registry_only_tool__",
            toolset="terminal",
            schema={"name": "__probe_registry_only_tool__", "parameters": {"type": "object", "properties": {}}},
            handler=lambda args, **kw: "",
        )
        try:
            merged = set(resolve_toolset("terminal"))
            static = set(resolve_toolset("terminal", include_registry=False))
        finally:
            registry.deregister("__probe_registry_only_tool__")

        assert "terminal" in static, static
        # Registered into 'terminal' but not part of the static definition — it
        # must only appear in the merged view.
        assert "__probe_registry_only_tool__" in merged
        assert "__probe_registry_only_tool__" not in static

    def test_static_view_threads_through_includes(self):
        # 'debugging' has direct tools [terminal, process] and includes [web, file]
        static = set(resolve_toolset("debugging", include_registry=False))
        assert {"terminal", "process_manage"} <= static
        assert "web_search" in static
        assert "read_file" in static

    def test_registry_only_toolset_static_view_is_empty(self):
        assert resolve_toolset("__definitely_not_a_real_toolset__", include_registry=False) == []

class TestResolveToolsetMemo:
    """Measured-work pins for the generation-keyed resolution memo."""

    def test_generation_bump_invalidates_memo(self, monkeypatch):
        """A registry mutation (generation bump) must force a fresh resolve."""
        from tools.registry import registry

        toolsets_mod._resolve_toolset_memo.clear()
        get_toolset_calls = {"n": 0}

        orig_get_toolset = toolsets_mod.get_toolset

        def counting_get_toolset(name, *, include_registry=True):
            get_toolset_calls["n"] += 1
            return orig_get_toolset(name, include_registry=include_registry)

        monkeypatch.setattr(toolsets_mod, "get_toolset", counting_get_toolset)

        resolve_toolset("hermes-cli")
        assert get_toolset_calls["n"] == 1

        # Simulate a registry mutation bumping the generation.
        registry._generation += 1
        resolve_toolset("hermes-cli")
        assert get_toolset_calls["n"] == 2, (
            "generation bump must invalidate the memo and re-resolve"
        )


_EXACT_PROBE_PLUGIN = '''
def register(ctx):
    ctx.register_tool(name="exact_probe_read", toolset="exact_probe", handler=lambda args, **kw: "{}",
                      schema={"name": "exact_probe_read", "description": "probe",
                              "parameters": {"type": "object", "properties": {}}})
'''

_TWO_MCP_SERVERS = {"alpha": {"command": "alpha-mcp"}, "beta": {"url": "http://127.0.0.1:9/mcp"}}


class TestPlatformToolsetsExact:
    """``platform_toolsets_exact: [<platform>]`` makes that platform's saved list the whole set: the
    resolver adds nothing beside it, and without the key it adds what it does today."""

    @pytest.fixture
    def home(self, tmp_path, monkeypatch):
        home = tmp_path / "home"
        plugin_dir = home / "plugins" / "exact_probe"
        plugin_dir.mkdir(parents=True)
        (plugin_dir / "plugin.yaml").write_text(
            yaml.safe_dump({"name": "exact_probe", "version": "0.1.0"}), encoding="utf-8")
        (plugin_dir / "__init__.py").write_text(_EXACT_PROBE_PLUGIN, encoding="utf-8")
        (home / "config.yaml").write_text(
            yaml.safe_dump({"plugins": {"enabled": ["exact_probe"]}}), encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setattr(toolsets_mod, "_warned_exact_platform_toolsets", set(), raising=False)
        from hermes_cli.plugins import discover_plugins
        discover_plugins()
        return home

    def test_an_exact_empty_list_gets_no_x_search_and_no_plugin_toolset(self, home, monkeypatch):
        monkeypatch.setenv("XAI_API_KEY", "xai-test-key")
        config = {"platform_toolsets": {"discord": []}}
        assert {"x_search", "exact_probe"} <= _get_platform_tools(config, "discord")

        config["platform_toolsets_exact"] = ["discord"]
        assert _get_platform_tools(config, "discord") == set()

    def test_an_exact_list_gets_only_what_it_names(self, home, monkeypatch):
        monkeypatch.setattr(toolsets_mod, "_RECENTLY_SHIPPED_TOOLSETS", frozenset({"todo"}))
        config = {
            "platform_toolsets": {"discord": ["web"]},
            "mcp_servers": dict(_TWO_MCP_SERVERS),
            "context": {"engine": "probe-engine"},
        }
        assert {"web", "alpha", "beta", "context_engine", "todo", "exact_probe"} <= _get_platform_tools(
            config, "discord")

        config["platform_toolsets_exact"] = ["discord"]
        assert _get_platform_tools(config, "discord") == {"web"}
        config["platform_toolsets"]["discord"] = ["web", "alpha", "exact_probe", "context_engine"]
        assert _get_platform_tools(config, "discord") == {"web", "alpha", "exact_probe", "context_engine"}

    def test_the_platforms_own_toolset_comes_only_through_its_named_composite(self, home, monkeypatch):
        # A toolset only the platform's composite carries (a plugin platform's own tools) is recovered
        # beside any saved list today; an exact list gets it only by naming that composite.
        bundle = TOOLSETS["hermes-discord"]
        monkeypatch.setitem(TOOLSETS, "hermes-discord", {**bundle, "tools": [*bundle["tools"], "native_probe_read"]})
        monkeypatch.setitem(TOOLSETS, "native_probe", {"description": "probe", "tools": ["native_probe_read"],
                                                       "includes": []})
        toolsets_mod._resolve_toolset_memo.clear()
        try:
            config = {"platform_toolsets": {"discord": ["web"]}}
            assert "native_probe" in _get_platform_tools(config, "discord")

            config["platform_toolsets_exact"] = ["discord"]
            assert "native_probe" not in _get_platform_tools(config, "discord")
            config["platform_toolsets"]["discord"] = ["hermes-discord"]
            assert "native_probe" in _get_platform_tools(config, "discord")
        finally:
            toolsets_mod._resolve_toolset_memo.clear()

    def test_an_exact_platform_without_a_saved_list_gets_nothing(self, home, caplog):
        config = {"toolsets": ["kanban"]}
        assert {"terminal", "kanban"} <= _get_platform_tools(config, "discord")

        config["platform_toolsets_exact"] = ["discord"]
        with caplog.at_level(logging.WARNING, logger="tools.toolsets"):
            assert _get_platform_tools(config, "discord") == set()
        assert "platform_toolsets.discord" in caplog.text

    @pytest.mark.parametrize("value", [["discord"], "discord", '["discord"]', ["Discord "], True, "discord,telegram",
                                       "discord telegram", " Discord , x ", '["discord"', "[discord]", "*", ["*"]])
    def test_every_form_naming_the_platform_and_an_unreadable_value_read_exact(self, home, value):
        config = {"platform_toolsets": {"discord": ["web"]}, "mcp_servers": dict(_TWO_MCP_SERVERS),
                  "platform_toolsets_exact": value}
        assert _get_platform_tools(config, "discord") == {"web"}

    @pytest.mark.parametrize("value", [None, [], False, ["telegram"], ""])
    def test_without_the_platform_in_the_key_resolution_is_unchanged(self, home, value):
        config = {"platform_toolsets": {"discord": ["web"]}, "mcp_servers": dict(_TWO_MCP_SERVERS),
                  "platform_toolsets_exact": value}
        assert _get_platform_tools(config, "discord") == {"web", "alpha", "beta", "exact_probe"}

    def test_names_resolve_as_before_and_disabled_toolsets_still_apply_last(self, home):
        config = {"platform_toolsets": {"discord": ["web", "terminal", "file"]},
                  "platform_toolsets_exact": ["discord"], "agent": {"disabled_toolsets": ["terminal"]}}
        assert _get_platform_tools(config, "discord") == {"web", "file"}

    def test_saving_from_the_tools_picker_keeps_the_key(self, home):
        from hermes_cli.config import load_config
        from hermes_cli.tools_config import _save_platform_tools

        (home / "config.yaml").write_text(yaml.safe_dump({
            "plugins": {"enabled": ["exact_probe"]}, "mcp_servers": dict(_TWO_MCP_SERVERS),
            "platform_toolsets": {"discord": ["web", "terminal"]}, "platform_toolsets_exact": ["discord"],
        }), encoding="utf-8")
        _save_platform_tools(load_config(), "discord", {"web"})

        reread = load_config()
        assert reread["platform_toolsets_exact"] == ["discord"]
        assert _get_platform_tools(reread, "discord") == {"web"}

    def test_an_exact_cli_without_a_saved_list_gives_a_tui_session_no_toolsets(self, home, monkeypatch):
        from agent import coding_context
        from tui_gateway import server

        monkeypatch.delenv("HERMES_TUI_TOOLSETS", raising=False)
        monkeypatch.setattr(coding_context, "coding_selection", lambda **_: None)
        (home / "config.yaml").write_text(yaml.safe_dump({"platform_toolsets_exact": ["cli"]}), encoding="utf-8")
        # [] is the zero-tool state; None would mean every toolset (#82010).
        assert server._load_enabled_toolsets("tui") == []

    def test_a_broken_edit_keeps_the_exact_list_of_the_last_good_read(self, home):
        from gateway.run import _load_gateway_config

        path = home / "config.yaml"
        path.write_text(yaml.safe_dump({
            "mcp_servers": dict(_TWO_MCP_SERVERS), "platform_toolsets": {"discord": ["web"]},
            "platform_toolsets_exact": ["discord"],
        }), encoding="utf-8")
        assert _get_platform_tools(_load_gateway_config(path), "discord") == {"web"}

        path.write_text("platform_toolsets: {discord: [web\nplatform_toolsets_exact: []\n", encoding="utf-8")
        assert _get_platform_tools(_load_gateway_config(path), "discord") == {"web"}

    def test_a_gateway_turn_reads_the_key_through_the_gateway_loader(self, home):
        from gateway.run import GatewayRunner, _load_gateway_config

        (home / "config.yaml").write_text(yaml.safe_dump({
            "plugins": {"enabled": ["exact_probe"]}, "mcp_servers": dict(_TWO_MCP_SERVERS),
            "platform_toolsets": {"discord": ["web"], "telegram": ["web"]},
            "platform_toolsets_exact": ["discord"],
        }), encoding="utf-8")
        runner = object.__new__(GatewayRunner)
        runner._delivery_adapter_for = lambda source: None
        user_config = _load_gateway_config(home / "config.yaml")

        discord = SimpleNamespace(platform="discord", chat_id="1")
        assert GatewayRunner._resolve_turn_toolsets(runner, user_config, discord, "discord") == (["web"], None)
        telegram = SimpleNamespace(platform="telegram", chat_id="1")
        enabled, _ = GatewayRunner._resolve_turn_toolsets(runner, user_config, telegram, "telegram")
        assert {"web", "alpha", "beta", "exact_probe"} <= set(enabled)
