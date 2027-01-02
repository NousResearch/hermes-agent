"""A tool declared with ``plugin.tool(schema=...)`` behaves like the same tool from ``ctx.register_tool``."""

import json

import pytest

from hermes_cli import plugins
from hermes_cli.plugin_validate import validate_plugin_dir
from tools.calls import handle_function_call
from tools.registry import registry

_SCHEMA = """
def schema(name):
    return {
        "name": name,
        "description": "Read rows from a table.",
        "parameters": {
            "type": "object",
            "properties": {
                "table": {"type": "string", "title": "Table"},
                "limit": {"type": "integer"},
                "ratio": {"type": "number"},
                "dry_run": {"type": "boolean"},
                "columns": {"type": "array", "items": {"type": "string"}},
                "filter": {"type": "object", "properties": {"rows": {"type": "array", "items": {"type": "integer"}}}},
                "note": {"type": ["string", "null"]},
            },
            "required": ["table"],
        },
    }
"""
_NATIVE = _SCHEMA + """
import json

def register(ctx):
    ctx.register_tool(name="native_read", toolset="native", schema=schema("native_read"),
                      handler=lambda args, **kwargs: json.dumps(args))
"""
_SDK = _SCHEMA + """
from hermes_sdk import Plugin

plugin = Plugin()

@plugin.tool(schema=schema("sdk_read"))
def read(args: dict) -> dict:
    return args
"""


@pytest.fixture(params=["in_process", "host"])
def both(tmp_path, monkeypatch, request):
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path / "empty"))
    (tmp_path / "config.yaml").write_text(
        f"plugins:\n  enabled: [native, sdk]\n  isolation: {request.param}\n")
    for name, source in (("native", _NATIVE), ("sdk", _SDK)):
        folder = tmp_path / "plugins" / name
        folder.mkdir(parents=True)
        (folder / "plugin.yaml").write_text(
            f"name: {name}\nversion: 1.0.0\ndescription: Read rows\nprovides_tools: [{name}_read]\n")
        (folder / "__init__.py").write_text(source)
    report = validate_plugin_dir(tmp_path / "plugins" / "sdk")
    assert report.ok and not report.warnings, report.to_dict()
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    assert not manager.failed_loads()
    yield
    manager.unload()


_CALLS = (
    {"table": "t", "limit": "5", "ratio": "0.5", "dry_run": "true"},
    {"table": "t", "columns": "name", "filter": '{"rows": ["1", "2"]}'},
    {"table": "t", "columns": '["a", "b"]', "filter": {"rows": "3"}},
    {"table": "t", "limit": None, "columns": None, "filter": {}, "dry_run": ""},
    {"table": "t", "note": None, "limit": "many", "undeclared": "5"},
    {"limit": 2.0},
)


def test_model_and_handler_see_what_a_native_tool_shows_them(both):
    (native,), (sdk,) = (registry.get_definitions({f"{kind}_read"}) for kind in ("native", "sdk"))
    assert native["function"].pop("name") == "native_read" and sdk["function"].pop("name") == "sdk_read"
    assert sdk == native
    received = {kind: [json.loads(handle_function_call(f"{kind}_read", dict(call))) for call in _CALLS]
                for kind in ("native", "sdk")}
    assert received["sdk"] == received["native"]
    assert received["sdk"][0] == {"table": "t", "limit": 5, "ratio": 0.5, "dry_run": True}
