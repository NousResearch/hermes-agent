"""plugins.isolation: host — ``ctx.inject_message(display_kind=...)`` from a hosted plugin: the keyword crosses
the host like any other, so the in-process and hosted answers agree."""

import json
from unittest.mock import MagicMock

import hermes_yaml as yaml
import pytest

from hermes_cli.plugins import PluginManager
from tests.hermes_cli.plugin_host_support import _home_with_plugins

INJECTING_PLUGIN = '''
import json

def register(ctx):
    def inject(args, **kw):
        kwargs = {"display_kind": args["display_kind"]} if "display_kind" in args else {}
        return json.dumps({"ok": ctx.inject_message("wake", session_key="agent:main:telegram:dm:42", **kwargs)})
    ctx.register_tool(name="injector_inject", toolset="injector", schema={"name": "injector_inject",
        "description": "d", "parameters": {"type": "object", "properties": {}}}, handler=inject)
'''


@pytest.mark.platforms("posix")  # the host is a child process
def test_the_display_kind_keyword_crosses_the_plugin_host(tmp_path, monkeypatch):
    from tools.registry import registry

    home = _home_with_plugins(tmp_path, monkeypatch, {"injector": INJECTING_PLUGIN})
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {
        "enabled": ["injector"], "isolation": "host",
        "entries": {"injector": {"allow_gateway_injection": True}}}}), encoding="utf-8")
    manager = PluginManager()
    manager.discover_and_load()
    injector = MagicMock(return_value=True)
    manager.set_gateway_message_injector(object(), injector)
    try:
        assert manager._plugins["injector"].error is None

        def call(**args):
            return json.loads(registry.dispatch("injector_inject", args, scope=manager.scope_key))["ok"]

        assert call(display_kind="hidden") is True
        assert call() is True
        assert call(display_kind="visible") is False  # refused where the real context validates it
    finally:
        manager.unload()
        manager._plugin_host().shutdown()

    hidden, omitted = (c.kwargs for c in injector.call_args_list)
    assert hidden["display_kind"] == "hidden" and hidden["plugin_id"] == "injector"
    assert "display_kind" not in omitted and len(injector.call_args_list) == 2
