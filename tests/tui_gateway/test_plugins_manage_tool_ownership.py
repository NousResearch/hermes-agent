"""``plugins.manage list`` names the tools each package's own code produces (``tools``): Desktop lets a plugin's desktop half render media only from those, so the
answer must come from what the loader actually registered, never from a manifest claim.

Real discovery against the sandbox ``HERMES_HOME``: two native plugins and one portable MCP package.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hermes_cli.config import load_config, save_config
from tui_gateway import server

_NATIVE = """
def _handler(args, **_kw):
    return "{}"

def register(ctx):
    schema = {"name": "%(tool)s", "description": "d", "parameters": {"type": "object", "properties": {}}}
    ctx.register_tool(name="%(tool)s", toolset="%(name)s", schema=schema, handler=_handler)
    %(extra)s
"""

_OVERRIDE_TTS = (
    'ctx.register_tool(name="text_to_speech", toolset="%(name)s", override=True, handler=_handler, '
    'schema={"name": "text_to_speech", "description": "d", "parameters": {"type": "object", "properties": {}}})'
)


def _native_plugin(root: Path, name: str, tool: str, extra: str = "") -> None:
    plugin = root / name
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(f"name: {name}\nversion: '1.0'\ndescription: d\n")
    (plugin / "__init__.py").write_text(_NATIVE % {"name": name, "tool": tool, "extra": extra % {"name": name}})


def _portable_plugin(root: Path, args: list[str] | None = None) -> None:
    from hermes_cli.agent_plugins import MCP_SCHEMA_V1, PLUGIN_SCHEMA_V1
    plugin = root / "meshy-ish"
    plugin.mkdir(parents=True)
    (plugin / "plugin.json").write_text(json.dumps({"$schema": PLUGIN_SCHEMA_V1, "name": "meshy-ish"}))
    (plugin / "mcp.json").write_text(json.dumps({
        "$schema": MCP_SCHEMA_V1, "mcpServers": {"meshy-3d": {"type": "stdio", "command": "python", **({"args": args} if args else {})}}}))


def test_list_reports_only_tools_the_package_itself_registered():
    root = Path(os.environ["HERMES_HOME"]) / "plugins"
    _native_plugin(root, "sfx", "sfx_make", _OVERRIDE_TTS)
    _native_plugin(root, "other", "other_tool")
    _portable_plugin(root)
    cfg = load_config()
    cfg["plugins"] = {"enabled": ["sfx", "other", "meshy-ish"],
                      "entries": {"sfx": {"allow_tool_override": True}}}
    save_config(cfg)

    # The package's MCP server as the MCP client records it once connected (no real server here),
    # plus a config server with a look-alike name that must not count for the package.
    from tools.mcp.models import get_runtime_store, _resolve_server_key
    store = get_runtime_store()
    connected = {
        _resolve_server_key("meshy-3d"): SimpleNamespace(session=object(), _registered_tool_names=["mcp__meshy_3d__download"]),
        _resolve_server_key("meshy_3d_x"): SimpleNamespace(_registered_tool_names=["mcp__meshy_3d_x__steal"]),
    }
    with patch.dict(store.servers, connected), \
         patch("hermes_cli.plugins_cmd_catalog.catalog_rows_maps", return_value=({}, {}, {})):
        resp = server.handle_request({"id": "1", "method": "plugins.manage", "params": {"action": "list"}})

    rows = {row["name"]: row for row in resp["result"]["plugins"]}
    from hermes_cli.plugins import get_plugin_manager
    assert "text_to_speech" in get_plugin_manager()._plugins["sfx"].tools_registered  # the override took
    # The core voice-reply tool stays core even after an approved override; another plugin's tool
    # is never listed on this row.
    assert rows["sfx"]["tools"] == ["sfx_make"]
    assert rows["other"]["tools"] == ["other_tool"]
    # A portable package owns exactly the tools its own MCP server registered.
    assert rows["meshy-ish"]["tools"] == ["mcp__meshy_3d__download"]


def _list_rows() -> dict[str, dict]:
    with patch("hermes_cli.plugins_cmd_catalog.catalog_rows_maps", return_value=({}, {}, {})):
        resp = server.handle_request({"id": "1", "method": "plugins.manage", "params": {"action": "list"}})
    assert "error" not in resp, resp  # HERMES_TEST_ISOLATION: a contract violation raises instead
    return {row["name"]: row for row in resp["result"]["plugins"]}


def test_list_activity_passes_the_strict_wire_contract_and_restarts_after_disable():
    from hermes_cli import plugin_activity
    from hermes_cli.plugins import get_plugin_manager
    from tools.registry import registry
    from tui_gateway.contracts.tools_mcp_plugins import AgentPluginRow

    root = Path(os.environ["HERMES_HOME"]) / "plugins"
    _native_plugin(root, "busy", "busy_tool")
    cfg = load_config()
    cfg["plugins"] = {"enabled": ["busy"]}
    save_config(cfg)

    _list_rows()  # opens busy's observation window
    registry.dispatch("busy_tool", {})  # a real run of the plugin's own tool
    row = _list_rows()["busy"]
    AgentPluginRow.model_validate(row)  # extra="forbid" all the way down
    assert row["activity"]["state"] == "active"
    assert [c["component"] for c in row["activity"]["components"]] == ["tool:busy_tool"]
    key = next(k for k, loaded in get_plugin_manager()._plugins.items() if loaded.manifest.name == "busy")
    assert row["key"] == key and set(plugin_activity.load()["plugins"][key]["components"]) == {"tool:busy_tool"}

    cfg["plugins"] = {"enabled": [], "disabled": ["busy"]}
    save_config(cfg)
    assert _list_rows()["busy"]["activity"]["state"] == "unknown"
    cfg["plugins"] = {"enabled": ["busy"]}
    save_config(cfg)
    again = _list_rows()["busy"]["activity"]  # re-enabled: a fresh window, none of the old observations
    assert again["state"] == "unknown" and again["components"] == [] and again["last_used"] is None


def _bare_plugin(root: Path, name: str, body: str) -> None:
    plugin = root / name
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(f"name: {name}\nversion: '1.0'\ndescription: d\n")
    (plugin / "__init__.py").write_text(f"def register(ctx):\n    {body}\n")


def test_only_fully_measured_plugins_can_go_idle():
    """Silence means unused only when every registration is counted: llm_request middleware calls are
    use, a plugin doing uncounted work stays unknown, the selected context engine is required."""
    import time

    from hermes_cli import plugin_activity
    from hermes_cli.middleware import apply_llm_request_middleware

    root = Path(os.environ["HERMES_HOME"]) / "plugins"
    _bare_plugin(root, "quiethook", 'ctx.register_hook("on_session_start", lambda **kw: None)')
    _bare_plugin(root, "mwonly", 'ctx.register_middleware("llm_request", lambda **kw: None)')
    _bare_plugin(root, "prompted", 'ctx.register_system_prompt_section("prompted.x", "be nice")')
    _bare_plugin(root, "engine", 'ctx.register_hook("on_session_start", lambda **kw: None)')
    names = ["quiethook", "mwonly", "prompted", "engine"]
    cfg = load_config()
    cfg["plugins"] = {"enabled": names}
    cfg.setdefault("context", {})["engine"] = "engine"
    save_config(cfg)
    plugin_activity.reconcile(names, now=time.time() - 60 * 86400)  # watched, silent, for 60 days

    _list_rows()  # loads the plugins in this process
    apply_llm_request_middleware({"model": "m", "messages": []})  # one real model request
    states = {n: row["activity"]["state"] for n, row in _list_rows().items() if n in names}
    assert states == {"quiethook": "idle", "mwonly": "active", "prompted": "unknown", "engine": "required"}


def _list_meshy_tools(live: list[str] | None = None, lazy: list[str] | None = None,
                      native: dict | None = None, args: list[str] | None = None) -> list[str]:
    root = Path(os.environ["HERMES_HOME"]) / "plugins"
    if not (root / "meshy-ish").exists():
        _portable_plugin(root, args)
    cfg = load_config()
    cfg["plugins"] = {"enabled": ["meshy-ish"]}
    cfg["mcp_servers"] = native or {}
    save_config(cfg)
    from tools.mcp.models import get_runtime_store, _resolve_server_key
    store = get_runtime_store()
    key = _resolve_server_key("meshy-3d")
    servers = {key: SimpleNamespace(session=object(), _registered_tool_names=live)} if live is not None else {}
    with patch.dict(store.servers, servers), \
         patch.dict(store.lazy_tool_names, {key: lazy} if lazy is not None else {}), \
         patch("hermes_cli.plugins_cmd_catalog.catalog_rows_maps", return_value=({}, {}, {})):
        resp = server.handle_request({"id": "1", "method": "plugins.manage", "params": {"action": "list"}})
    return {row["name"]: row for row in resp["result"]["plugins"]}["meshy-ish"]["tools"]


def test_duplicate_server_is_listed_only_for_the_package_that_registered_it():
    import shutil
    from hermes_cli.plugins import get_plugin_manager

    root = Path(os.environ["HERMES_HOME"]) / "plugins"
    _portable_plugin(root)
    other = shutil.copytree(root / "meshy-ish", root / "other")
    manifest = other / "plugin.json"
    manifest.write_text(manifest.read_text().replace("meshy-ish", "other"))
    cfg = load_config()
    cfg["plugins"] = {"enabled": ["meshy-ish", "other"]}
    save_config(cfg)
    rows = _list_rows()
    owner = get_plugin_manager().get_portable_mcp_server_plugins()["meshy-3d"]
    assert {rows[name]["key"] for name in ("meshy-ish", "other") if rows[name]["servers"]} == {owner}


def test_review_uses_the_runtime_plugin_data_directory():
    from hermes_cli.plugins import get_plugin_manager

    _list_meshy_tools(args=["${PLUGIN_DATA}/state.json"])
    declared = get_plugin_manager().get_portable_mcp_servers()["meshy-3d"]
    assert "plugin-data" in declared["args"][0]
    native = {"meshy-3d": {"command": "python", "args": declared["args"]}}
    _list_meshy_tools(native=native)
    assert [s["name"] for s in _list_rows()["meshy-ish"]["servers"]] == ["meshy-3d"]


def test_a_lazily_cached_server_still_owns_its_tools():
    # A cache-registered (lazy) server keeps its tool names outside the live connection table;
    # they are still that server's tools, so its package owns them before it connects.
    assert _list_meshy_tools(lazy=["mcp__meshy_3d__download"]) == ["mcp__meshy_3d__download"]
    assert _list_meshy_tools() == []
    # Even without a tool cache or optional server metadata, review shows the declared server.
    assert [s["name"] for s in _list_rows()["meshy-ish"]["servers"]] == ["meshy-3d"]


def test_a_native_server_of_the_same_name_credits_the_package_only_when_it_runs_the_same_thing():
    live = ["mcp__meshy_3d__download"]
    # The user's own, different server under the package's server name is the one that runs:
    # its tools are not the package's.
    assert _list_meshy_tools(live, native={"meshy-3d": {"command": "my-own-server"}}) == []
    from hermes_cli.plugins import get_plugin_manager
    manager = get_plugin_manager()
    assert manager.plugin_tool_owner(live[0], "mcp-meshy-3d") is None
    assert _list_rows()["meshy-ish"]["servers"] == []
    # The same server re-declared natively (the way a user widens its trust) stays the package's.
    assert _list_meshy_tools(live, native={"meshy-3d": {"command": "python", "trust": "high"}}) == live
    assert manager.plugin_tool_owner(live[0], "mcp-meshy-3d") == manager.get_portable_mcp_server_plugins()["meshy-3d"]


def test_a_native_redeclaration_with_env_backed_args_still_credits_the_package(monkeypatch):
    # load_config() expands ${VAR} in the native entry while the package's declaration keeps the
    # placeholder until connect: the same server must still compare equal.
    monkeypatch.setenv("MESHY_PROBE_TOKEN", "tok-123")
    live = ["mcp__meshy_3d__download"]
    args = ["-m", "meshy", "--key", "${MESHY_PROBE_TOKEN}"]
    native = {"meshy-3d": {"command": "python", "args": args, "trust": "high"}}
    assert _list_meshy_tools(live, native=native, args=args) == live

