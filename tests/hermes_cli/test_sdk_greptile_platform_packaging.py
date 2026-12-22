"""Hosted SDK callbacks get the declared records, and the host package keeps its facade and policy shape."""

import ast
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import hermes_cli.plugin_sdk as facade
from gateway.platform_adapter import ButtonPress, RouteRequest
from hermes_cli import plugins
from hermes_cli.plugin_sdk.platform import bind_endpoints
from hermes_cli.plugin_host_wire import Record, decode, encode
from hermes_cli.plugin_validate import validate_plugin_dir
from hermes_sdk import Plugin
from hermes_sdk.platform import RouteResponse
from tests.hermes_cli.plugin_host_support import _home_with_plugins

_PRESS = ButtonPress("telegram", "7", "42", "yes", message_id="9")
_REQUEST = RouteRequest("POST", "/files/a", {"name": "a"}, {"__bytes__": "tag"}, b"\x00\xff", "text/plain")

_COPIES = """
import json, os
from dataclasses import asdict, replace
from hermes_sdk import Plugin
from hermes_sdk.platform import ButtonPress, RouteRequest, RouteResponse

plugin = Plugin()

@plugin.button("copy")
def tap(services, press):
    assert isinstance(press, ButtonPress)
    return json.dumps([os.getpid(), asdict(replace(press, payload="again"))])

@plugin.http_route("POST", "/files/{name}")
async def upload(services, request):
    assert isinstance(request, RouteRequest)
    fields = asdict(replace(request, path="/again"))
    fields["body"] = fields["body"].hex()
    return RouteResponse(201, json.dumps([os.getpid(), fields]))
"""


class _Endpoints:
    """Keeps the callbacks `bind_endpoints` registers."""

    def register_sdk_button(self, prefix, press):
        self.press = press

    def register_sdk_http_route(self, method, path, handle):
        self.handle = handle


def test_endpoint_callbacks_rebuild_wire_records_and_pass_real_ones_through():
    seen: list[object] = []
    plugin = Plugin()
    plugin.button("copy")(lambda services, press: seen.append(press))

    @plugin.http_route("POST", "/files/{name}")
    def upload(services, request):
        seen.append(request)
        return RouteResponse()

    ctx = _Endpoints()
    bind_endpoints(ctx, plugin, None)
    for callback, sent in ((ctx.press, _PRESS), (ctx.handle, _REQUEST)):
        crossed = decode(json.loads(json.dumps(encode(sent))))
        assert type(crossed) is Record
        callback(crossed)
        callback(sent)
        rebuilt, same = seen[-2:]
        assert type(rebuilt) is type(sent) and rebuilt == sent
        assert same is sent


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_plugins_copy_presses_and_requests_in_both_loaders(tmp_path, monkeypatch, isolation):
    _home_with_plugins(tmp_path, monkeypatch, {"copies": _COPIES}, isolation=isolation)
    manager = plugins.get_plugin_manager()
    manager.discover_and_load(force=True)
    host = manager._running_plugin_host()
    try:
        assert not manager.failed_loads()
        assert (host is not None) == (isolation == "host")
        pid = host.info["pid"] if host else os.getpid()
        ((button, _),) = manager._platform_handler_factories["telegram"]
        ((route, _),) = manager._platform_handler_factories["api_server"]
        assert json.loads(asyncio.run(button.press(_PRESS))) == [pid, {
            "platform": "telegram", "chat_id": "7", "user_id": "42", "payload": "again",
            "message_id": "9", "thread_id": None,
        }]
        reply = asyncio.run(route.handle(_REQUEST))
        assert reply.status == 201
        assert json.loads(reply.body) == [pid, {
            "method": "POST", "path": "/again", "params": {"name": "a"}, "query": {"__bytes__": "tag"},
            "body": "00ff", "content_type": "text/plain",
        }]
    finally:
        manager.unload()
        if host:
            host.shutdown()


def test_the_package_initializer_only_imports():
    source = Path(facade.__file__).read_text(encoding="utf-8")
    docstring, *body = ast.parse(source).body
    assert isinstance(docstring, ast.Expr)
    *imports, surface = body
    assert all(isinstance(node, ast.ImportFrom) for node in imports)
    assert isinstance(surface, ast.Assign) and ast.unparse(surface.targets[0]) == "__all__"
    documented = ast.get_docstring(ast.parse(source)) or ""
    modules = {path.stem for path in Path(facade.__file__).parent.glob("*.py")} - {"__init__"}
    assert not {name for name in modules if f"`{name}`" not in documented}


def test_the_sdk_imports_no_host_module():
    code = ("import sys, hermes_sdk; "
            "print([m for m in sys.modules if m.split('.')[0] in ('hermes_cli', 'gateway', 'agent', 'tools')])")
    root = Path(facade.__file__).parents[2]
    result = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=60,
                            check=True)
    assert result.stdout.strip() == "[]"


def test_the_validation_probe_serves_the_real_policy_to_provider_factories(tmp_path):
    package = tmp_path / "factory"
    package.mkdir()
    (package / "plugin.yaml").write_text(
        "name: factory\nversion: 1.0.0\ndescription: d\nauthor: a\nprovides_tools: []\n", encoding="utf-8")
    (package / "__init__.py").write_text("""
from hermes_sdk import Plugin
from hermes_sdk.providers import WebSearchProvider

plugin = Plugin()

@plugin.provider
def search(services):
    assert services.settings.get("limit", 5) == 5
    assert services.state.get("cursor", "none") == "none"
    assert services.data_dir.is_relative_to(services.profile_home)
    assert services.media_dir("audio").is_relative_to(services.profile_home)
    assert services.policy.version()
    assert services.skills() == ()

    class Search(WebSearchProvider):
        name = "factory"

        def is_available(self):
            return True

    return Search()
""", encoding="utf-8")
    report = validate_plugin_dir(package)
    assert [(ok, detail) for name, ok, detail in report.checks if name == "capability probe"] == [
        (True, "register() ran in isolation")]
