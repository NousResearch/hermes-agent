"""A plugin tool registered with ``parallel_safe=True`` joins a parallel batch; one without it stays a barrier."""

import json
import uuid
from types import SimpleNamespace

import pytest

import hermes_yaml as yaml

from agent.tool_dispatch_helpers import _plan_tool_batch_segments
from hermes_cli.plugins import discover_plugins

_PLUGIN = '''
def _schema(name):
    return {"name": name, "description": name, "parameters": {"type": "object", "properties": {}}}

def register(ctx):
    ctx.register_tool(name="par_stub_read", toolset="par_stub", schema=_schema("par_stub_read"),
                      handler=lambda args, **kw: "{}", parallel_safe=True)
    ctx.register_tool(name="par_stub_write", toolset="par_stub", schema=_schema("par_stub_write"),
                      handler=lambda args, **kw: "{}")
'''


def _tc(name, **args):
    return SimpleNamespace(id=f"call_{uuid.uuid4().hex[:8]}", type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def _kinds(segments):
    return [kind for kind, _ in segments]


@pytest.fixture
def registered_plugin(tmp_path, monkeypatch):
    home = tmp_path / "home"
    plugin_dir = home / "plugins" / "par_stub"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(yaml.safe_dump({"name": "par_stub", "version": "0.1.0"}), encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(_PLUGIN, encoding="utf-8")
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["par_stub"]}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    discover_plugins()


def test_parallel_safe_plugin_tool_runs_in_a_parallel_batch(registered_plugin):
    from tools.registry import registry
    assert registry.get_entry("par_stub_read").parallel_safe is True
    assert registry.get_entry("par_stub_write").parallel_safe is False  # default off

    reads = [_tc("par_stub_read"), _tc("par_stub_read"), _tc("web_search")]
    assert _kinds(_plan_tool_batch_segments(reads)) == ["parallel"]

    # A plugin tool without the option is still a barrier between the parallel runs.
    mixed = [_tc("par_stub_read"), _tc("par_stub_read"), _tc("par_stub_write"),
             _tc("par_stub_read"), _tc("par_stub_read")]
    segments = _plan_tool_batch_segments(mixed)
    assert _kinds(segments) == ["parallel", "sequential", "parallel"]
    assert [tc.id for _, calls in segments for tc in calls] == [tc.id for tc in mixed]

    # Without the option both writes run one after another.
    assert _kinds(_plan_tool_batch_segments([_tc("par_stub_write"), _tc("par_stub_write")])) == ["sequential"]


def test_parallel_safe_plugin_read_can_overlap_same_path_write(registered_plugin, tmp_path):
    path = str(tmp_path / "notes.txt")
    calls = [_tc("par_stub_read", path=path), _tc("write_file", path=path, content="new")]
    assert _plan_tool_batch_segments(calls) == [("parallel", calls)]
