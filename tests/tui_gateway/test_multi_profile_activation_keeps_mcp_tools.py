"""A gateway launched for a NAMED profile connects its MCP servers before anything else runs, keyed
by bare server name. When the process later starts hosting another profile home (for example the
web server binding the default profile at boot to list Hermes Cloud machines),
``activate_multi_profile_hosting`` makes every later lookup profile-scoped. The servers connected
before the switch must stay reachable from the launch profile's own turns; otherwise its MCP tools
silently drop out of every session."""
from pathlib import Path
import types

import pytest

import hermes_constants
from tools.mcp.models import get_runtime_store

_store = get_runtime_store()


@pytest.fixture
def named_launch_profile(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    bot = root / "profiles" / "bot"
    bot.mkdir(parents=True)
    (root / "config.yaml").write_text("model: {default: m}\n", encoding="utf-8")
    (bot / "config.yaml").write_text("model: {default: m}\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(bot))       # what `hermes -p bot gateway run` sets
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    return bot


def _connect(name):
    """Startup MCP discovery for one server: adopt it and register its tool."""
    from tools.mcp.handlers import _register_server_tools
    from tools.mcp.manager import _adopt_server
    cfg = {"url": "https://mcp.example/" + name}
    tool = types.SimpleNamespace(name="t", description="d", inputSchema={"type": "object", "properties": {}},
                                 annotations=None)
    srv = types.SimpleNamespace(name=name, session=object(), _config=cfg, _tools=[tool], tool_timeout=30,
                                initialize_result=None, _registered_tool_names=[], _sampling=None,
                                _is_recycled_stdio=lambda: False)
    _adopt_server(name, srv)
    srv._registered_tool_names = _register_server_tools(name, srv, cfg)
    return srv


def _forget(name, home):
    from tools.registry import registry
    for key in [k for k in _store.servers if (k[1] if isinstance(k, tuple) else k) == name]:
        _store.servers.pop(key, None)
        _store.scope_keys.pop(key, None)
        _store.tool_scopes.pop(key, None)
    for slot in (None, hermes_constants.hermes_home_key(home)):
        registry.deregister(f"mcp__{name}__t", scope=slot)


def test_named_launch_profile_keeps_its_mcp_tools_after_multi_profile_activation(named_launch_profile):
    from gateway.run import _profile_runtime_scope
    from tools.mcp.handlers import _make_check_fn
    from tools.registry import registry
    from tui_gateway.launch_profile_policy import activate_multi_profile_hosting
    bot = named_launch_profile
    _connect("github")
    try:
        check = _make_check_fn("github")
        assert check()
        activate_multi_profile_hosting()                # e.g. the boot-time default-profile bind
        with _profile_runtime_scope(bot):               # a later turn of the launch profile
            assert check(), "the launch profile's MCP server vanished after the switch"
            assert registry.get_entry("mcp__github__t") is not None
    finally:
        _forget("github", bot)


def test_server_connected_after_activation_stays_visible_to_the_launch_profile(named_launch_profile):
    """The other order needs no re-key: discovery under multiplexing keys by the launch home."""
    from gateway.run import _profile_runtime_scope
    from tools.mcp.handlers import _make_check_fn
    from tools.registry import registry
    from tui_gateway.launch_profile_policy import activate_multi_profile_hosting
    bot = named_launch_profile
    activate_multi_profile_hosting()
    try:
        _connect("linear")            # startup discovery, now under multiplexing
        with _profile_runtime_scope(bot):
            assert _make_check_fn("linear")()
            assert registry.get_entry("mcp__linear__t") is not None
    finally:
        _forget("linear", bot)
