"""A plugin built only on hermes_sdk loads through real discovery and behaves as declared."""

import json
import shutil
from pathlib import Path

import hermes_yaml as yaml
import pytest

from hermes_cli.plugins import PluginManager
from tools.registry import registry

FIXTURE = Path(__file__).parent / "fixtures" / "sdk_units"


@pytest.fixture
def manager(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes-home"
    shutil.copytree(FIXTURE, hermes_home / "plugins" / "sdk-units")
    (hermes_home / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": ["sdk-units"]}}), encoding="utf-8")
    empty_bundled = tmp_path / "bundled-plugins"
    empty_bundled.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty_bundled))
    mgr = PluginManager()
    mgr.discover_and_load()
    loaded = mgr._plugins["sdk-units"]
    assert loaded.error is None, loaded.error
    return mgr


def test_tool_schema_comes_from_the_signature_and_docstring(manager):
    entry = registry.get_entry("convert_length", scope=manager.scope_key)
    assert entry.toolset == "units"
    assert entry.schema == {
        "name": "convert_length",
        "description": "Convert a length between metres, kilometres and feet.",
        "parameters": {
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "The length to convert."},
                "from_unit": {"type": "string", "enum": ["m", "km", "ft"], "description": "The unit of ``value``."},
                "to_unit": {"type": "string", "enum": ["m", "km", "ft"], "description": "The unit to return.",
                            "default": "m"},
            },
            "required": ["value", "from_unit"],
        },
    }


def test_tool_runs_through_the_registry(manager):
    result = registry.dispatch("convert_length", {"value": 2, "from_unit": "km"}, scope=manager.scope_key,
                               task_id="t1", session_id="s1")
    assert json.loads(result) == {"value": 2000.0, "unit": "m"}


def test_tool_error_reaches_the_model_as_an_error_result(manager):
    result = registry.dispatch("convert_length", {"value": -1, "from_unit": "m"}, scope=manager.scope_key)
    assert json.loads(result) == {"error": "a length cannot be negative"}


def test_missing_argument_is_refused_before_the_tool_runs(manager):
    result = registry.dispatch("convert_length", {"from_unit": "ft"}, scope=manager.scope_key)
    assert json.loads(result) == {
        "error": "convert_length is missing required argument(s): value. The tool was NOT invoked."}


def test_hook_receives_the_fields_it_declares(manager):
    import sys
    module = sys.modules[manager._plugins["sdk-units"].module.__name__]
    manager.invoke_hook("on_session_start", session_id="sdk-session", resumed=False, platform="cli")
    assert module.sessions == ["sdk-session"]


def test_slash_command_is_registered(manager):
    command = manager._plugin_commands["units"]
    assert command["handler"]("") == "m, km, ft"
