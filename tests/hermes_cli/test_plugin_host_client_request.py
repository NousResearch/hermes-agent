"""plugins.isolation: host — ``ctx.request_client`` from a hosted plugin's tool: a Stop aimed at the tool's
thread ends the wait, and the payload arrives as the JSON the plugin sent."""

import json
import threading
import time

import pytest

from hermes_cli.plugins import PluginManager
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tests.waiting import wait_until

ASKING_PLUGIN = '''
import json
from hermes_cli.plugin_rpc import PluginClientRequestError

def register(ctx):
    def ask(args, **kw):
        try:
            return json.dumps({"value": ctx.request_client("s1", "canvas.run", args.get("payload"), timeout=20)})
        except PluginClientRequestError as exc:
            return json.dumps({"reason": exc.reason})
    ctx.register_tool(name="asker_ask", toolset="asker", schema={"name": "asker_ask", "description": "d",
        "parameters": {"type": "object", "properties": {}}}, handler=ask)
'''


@pytest.mark.platforms("posix")  # the host is a child process
def test_a_hosted_request_honours_stop_and_keeps_its_json(tmp_path, monkeypatch):
    from gateway import session_plugin_rpc
    from tools.context import is_interrupted, set_interrupt
    from tools.registry import registry

    asked = []

    def ask_session_client(session_id, params, *, timeout):
        asked.append(params)
        if params["payload"] == "wait":
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline and not is_interrupted():
                time.sleep(0.05)  # health: allow HX013 -- a stand-in for the gateway's interruptible wait
            return None
        return {"ok": True, "value": params["payload"]}

    monkeypatch.setattr(session_plugin_rpc, "ask_session_client", ask_session_client)
    _home_with_plugins(tmp_path, monkeypatch, {"asker": ASKING_PLUGIN})
    manager = PluginManager()
    manager.discover_and_load()
    try:
        assert manager._plugins["asker"].error is None
        note = {"__record__": "Note", "title": "review"}
        answer = json.loads(registry.dispatch("asker_ask", {"payload": note}, scope=manager.scope_key))
        assert answer == {"value": note} and asked[-1]["payload"] == note

        out, started = {}, time.monotonic()
        worker = threading.Thread(target=lambda: out.setdefault("answer", json.loads(
            registry.dispatch("asker_ask", {"payload": "wait"}, scope=manager.scope_key))))
        worker.start()
        wait_until(lambda: asked[-1]["payload"] == "wait", timeout=10)
        set_interrupt(True, worker.ident)
        try:
            worker.join(10)
        finally:
            set_interrupt(False, worker.ident)
        assert out["answer"] == {"reason": "unanswered"} and time.monotonic() - started < 10
    finally:
        manager.unload()
        manager._plugin_host().shutdown()
