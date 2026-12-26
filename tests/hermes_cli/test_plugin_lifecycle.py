"""Read profile snapshots from an installed plugin, with and without a worker process."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.delegation_context import delegated_child_context
from agent.subagents.results import _fire_subagent_stop_hooks
from cron.execution_identity import current_cron_execution, enter_cron_execution, exit_cron_execution
from hermes_cli import lifecycle, plugins
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.registry import registry


_PLUGIN = """
import json
import os
from dataclasses import asdict
from cron.execution_identity import CronExecution
from hermes_cli.plugin_events import PluginInventory, RegisteredPlugin, RegisteredTool, SubagentEvent


def register(ctx):
    seen = []

    def observe(event: SubagentEvent):
        assert isinstance(event, SubagentEvent)
        seen.append(asdict(event))

    def report(args, **kwargs):
        snapshot = ctx.inventory()
        assert isinstance(snapshot, PluginInventory) and isinstance(snapshot.tools, tuple)
        own = next(item for item in snapshot.plugins if item.key == ctx.plugin_id)
        assert isinstance(own, RegisteredPlugin)
        tool = next(t for t in snapshot.tools if t.name == "run_report")
        assert isinstance(tool, RegisteredTool)
        run = ctx.current_cron_execution()
        assert run is None or isinstance(run, CronExecution)
        return json.dumps(dict(pid=os.getpid(), execution=run.execution_id if run else None,
                               plugin=own.enabled, tool=asdict(tool), events=seen))

    ctx.register_subagent_observer(observe)
    ctx.register_tool(name="run_report", toolset="reports", description="Latest run",
                      schema={"parameters": {"type": "object", "properties": {}}}, handler=report)
"""


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_profile_inventory_and_delegation_events(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"reporter": _PLUGIN}, isolation=mode)
    manager = plugins.get_plugin_manager()
    manager.discover_and_load(force=True)

    def report() -> dict:
        result = registry.dispatch("run_report", {}, scope=manager.scope_key)
        assert isinstance(result, str)
        return json.loads(result)

    try:
        assert not manager.failed_loads()
        initial = report()
        assert (initial["pid"] != os.getpid()) == (mode == "host")
        assert initial["plugin"] and initial["events"] == [] and initial["execution"] is None
        assert initial["tool"] == {"name": "run_report", "toolset": "reports", "description": "Latest run"}
        token = enter_cron_execution({"id": "job"}, "run-1", {"source": "direct"})
        try:
            assert report()["execution"] == "run-1"
            with delegated_child_context("child"):
                assert report()["execution"] is None
            other = home.parent / "second"
            other.mkdir()
            binding = set_hermes_home_override(other)
            try:
                assert current_cron_execution() is None
                assert registry.get_entry("run_report") is None
                assert report()["tool"] == initial["tool"]
                foreign = enter_cron_execution({"id": "other"}, "run-2", {"source": "direct"})
                try:
                    assert current_cron_execution() is not None
                    assert report()["execution"] is None
                finally:
                    exit_cron_execution(foreign)
            finally:
                reset_hermes_home_override(binding)
            assert report()["execution"] == "run-1"
        finally:
            exit_cron_execution(token)
        lifecycle.invoke_hook("subagent_start", parent_session_id="parent", parent_turn_id="turn",
                              child_session_id="child", child_role="leaf", child_goal="private", child_profile="coder")
        _fire_subagent_stop_hooks([{"task_index": 0, "status": "completed", "_child_role": "leaf",
                                    "summary": "private", "duration_seconds": 0.25}],
                                  {0: SimpleNamespace(session_id="child", _delegate_child_profile="coder")},
                                  SimpleNamespace(session_id="parent", _current_turn_id="turn"))
        final = report()
        assert final["execution"] is None
        ids = dict(parent_session_id="parent", parent_turn_id="turn", child_session_id="child", child_role="leaf",
                   child_profile="coder")
        assert final["events"] == [dict(ids, phase="start", status=None, duration_ms=None),
                                   dict(ids, phase="stop", status="completed", duration_ms=250)]
        assert manager.unload("reporter")
        assert not manager.has_hook("subagent_start") and not manager.has_hook("subagent_stop")
        assert registry.get_entry("run_report") is None
    finally:
        manager.unload()
        if mode == "host":
            manager._plugin_host().shutdown()
