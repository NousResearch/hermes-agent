"""A stale ``platform_toolsets.cli`` entry (a toolset whose plugin was uninstalled) must not refuse every
`hermes chat` (#138670): the profile default is the gateway's to resolve, only a picked list rides
session.create. The CLI's launch params go through the real gateway policy build (scripted transport)."""
from contextlib import asynccontextmanager

import pytest

from hermes_cli.gateway_connection import GatewayConnection
from hermes_cli.gateway_session_store import GatewaySessionStore
from tests.hermes_cli.test_gateway_session_store import FakeClient

CONFIG = {"agent": {}, "platform_toolsets": {"cli": ["terminal", "gone_plugin"]}}


@pytest.fixture
def store():
    client = FakeClient()

    @asynccontextmanager
    async def connect():
        yield client
    conn = GatewayConnection(connect=connect)
    conn.start(5)
    yield GatewaySessionStore(conn), client
    conn.close()


def _launch(monkeypatch, db, toolsets=None, coding=None):
    """``_build_cli_from_args`` then the session's gateway create; HermesCLI is the real toolset init on a
    bare host. Returns the CLI and the lines its startup printed."""
    import cli as cli_mod
    from hermes_cli.cli_init_mixin import CLIInitMixin
    monkeypatch.delenv("HERMES_SESSION_SOURCE", raising=False)
    monkeypatch.setattr(cli_mod, "CLI_CONFIG", CONFIG)
    monkeypatch.setattr("agent.coding_context.coding_selection", lambda **_: coding)
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_toolset_keys_nowait", lambda: set())
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_toolset_view_nowait", lambda: (set(), {}))
    printed = []

    class Host(CLIInitMixin):
        def __init__(self, toolsets=None, **_):
            self.model, self.requested_provider, self._resumed = "m1", "auto", False
            self.session_id, self._session_db, self.ignore_rules = "20261012_000000_abcdef", db, False
            self._console_print = printed.append
            self._init_toolsets(toolsets)
    monkeypatch.setattr(cli_mod, "HermesCLI", Host)
    host = cli_mod._build_cli_from_args(None, toolsets, None, None, None, None, None, None, None, False, None,
                                        False, False, False, None)
    host._ensure_gateway_session()
    return host, printed


def _created(client):
    return dict([c for c in client.calls if c[0] == "session.create"][-1][1])


def test_stale_profile_toolset_warns_and_the_session_is_created(store, monkeypatch):
    from gateway.session_local_inventory import _policy_tools, _unknown_toolsets
    from gateway.session_policy import build_policy
    from tests.hermes_cli import test_gateway_session_store as fake
    db, client = store
    # The gateway judges the profile list against its own plugins and reports the stale name with the
    # session (``unknown_toolsets``); the CLI prints main's "Unknown toolsets" line from it (PLG-7).
    params_seen = {}
    real_rpc = client.rpc

    async def rpc(method, *, _timeout=None, **params):
        reply = await real_rpc(method, **params)
        if method == "session.create":
            policy = params_seen["policy"] = build_policy(params, CONFIG)
            reply["info"]["unknown_toolsets"] = _unknown_toolsets(list(policy.current_toolsets(CONFIG)), CONFIG)
        return reply
    monkeypatch.setattr(client, "rpc", rpc)
    monkeypatch.setitem(fake.INFO, "enabled_toolsets", ["terminal"])
    host, printed = _launch(monkeypatch, db)
    assert len(printed) == 1 and "gone_plugin" in printed[0] and "terminal" not in printed[0], printed
    assert host.enabled_toolsets == ["terminal"]  # the gateway's resolved list, for display
    params = _created(client)
    assert "toolsets" not in params
    policy = params_seen["policy"]
    assert "terminal" in policy.toolsets
    _enabled, tools = _policy_tools(policy, CONFIG)
    assert "terminal" in {tool["function"]["name"] for tool in tools}
    # /new is a fresh session.create on the same profile default.
    host._new_session_id(None)
    assert "toolsets" not in _created(client)


def test_explicit_unknown_toolset_is_still_refused(store, monkeypatch):
    from gateway.session_policy import build_policy
    from persistence.core.errors import AuthorityRefusal
    db, client = store
    _launch(monkeypatch, db, toolsets="terminal,bogus")
    params = _created(client)
    assert params["toolsets"] == ["terminal", "bogus"]
    with pytest.raises(AuthorityRefusal, match="invalid_params"):
        build_policy(params, CONFIG)


def test_coding_posture_is_left_to_the_gateway(store, monkeypatch):
    db, client = store
    host, _printed = _launch(monkeypatch, db, coding=["terminal"])
    assert host.enabled_toolsets == ["terminal"]  # the local display still shows the posture
    assert "toolsets" not in _created(client)


@pytest.mark.parametrize("background", [True, False], ids=["background", "direct"])
def test_toolset_warning_uses_current_plugin_registrations(tmp_path, monkeypatch, background):
    """Last launch's keys omit a new plugin and still include an uninstalled one."""
    import threading

    from gateway.session_local_inventory import _unknown_toolsets
    from hermes_cli import plugins
    from tests.hermes_cli.test_plugins import _make_plugin_dir

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _make_plugin_dir(
        tmp_path / "plugins", "fresh",
        register_body=(
            'ctx.register_tool("fresh_read", "fresh_tools", {"name": "fresh_read", '
            '"description": "Read", "parameters": {"type": "object"}}, lambda args: "{}")'
        ),
    )
    cache = tmp_path / "cache" / "plugin_toolset_keys.json"
    cache.parent.mkdir(exist_ok=True)
    cache.write_text('{"toolset_keys": ["gone_plugin"], "portable_mcp": []}', encoding="utf-8")

    manager = plugins.get_plugin_manager()
    scan = manager._discover_and_load_inner
    discover = plugins.discover_plugins
    started, release = threading.Event(), threading.Event()

    def paused_scan():
        started.set()
        assert release.wait(10)
        scan()

    def join_scan(*args, **kwargs):
        release.set()
        return discover(*args, **kwargs)

    monkeypatch.setattr(manager, "_discover_and_load_inner", paused_scan)
    monkeypatch.setattr(plugins, "discover_plugins", join_scan)
    worker = threading.Thread(target=manager.discover_and_load)
    monkeypatch.setattr(plugins, "_background_discovery_thread", worker if background else None)
    worker.start()
    try:
        assert started.wait(10)
        assert _unknown_toolsets(["terminal"], {}) == []
        assert not release.is_set()
        assert _unknown_toolsets(["fresh_tools", "gone_plugin", "typo"], {}) == ["gone_plugin", "typo"]
    finally:
        release.set()
        worker.join(timeout=10)
        manager.unload()
