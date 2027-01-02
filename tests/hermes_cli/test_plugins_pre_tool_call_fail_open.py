"""pre_tool_call guard timeouts and the kanban lifecycle tools.

A ``pre_tool_call`` callback that timed out or was skipped made no decision. Ordinary tools
still fail closed, but the tools a kanban worker needs to close its own card fail open, so one
hung guard cannot leave a card claimed after the worker exits.
"""

import threading

from hermes_cli.plugins import (
    _PRE_TOOL_CALL_TIMEOUT_BLOCK_MESSAGE,
    PluginManager,
    resolve_pre_tool_block,
)
from hermes_cli.plugins_dispatch import _PRE_TOOL_CALL_FAIL_OPEN_TOOLS
from tools.kanban_tools import _RUN_LIFECYCLE_TOOLS


def test_pre_tool_call_timeout_fails_open_for_kanban_lifecycle_tools(monkeypatch):
    """A hung guard must not stop a kanban worker closing its own card (kanban_block refused,
    card left claimed). Other tools stay fail-closed."""
    import hermes_cli.plugins as plugins_mod

    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 0.1)
    hold = threading.Event()

    def hung_policy(**_kwargs):
        hold.wait(timeout=10.0)

    def denying_policy(tool_name=None, **_kwargs):
        if tool_name == "kanban_comment":
            return {"action": "block", "message": "guard said no"}

    mgr = PluginManager()
    mgr._hooks["pre_tool_call"] = [hung_policy, denying_policy]
    monkeypatch.setattr(plugins_mod, "_plugin_manager", mgr)
    try:
        # First call times out; later calls hit the suppression window. Both fail closed.
        assert resolve_pre_tool_block("read_file", {"path": "x"}) == _PRE_TOOL_CALL_TIMEOUT_BLOCK_MESSAGE
        assert resolve_pre_tool_block("read_file", {"path": "y"}) == _PRE_TOOL_CALL_TIMEOUT_BLOCK_MESSAGE
        # Every tool that ends a run, taken from kanban_tools so a new one cannot be missed here.
        for tool in sorted(_RUN_LIFECYCLE_TOOLS | {"kanban_show", "kanban_heartbeat"}):
            assert tool in _PRE_TOOL_CALL_FAIL_OPEN_TOOLS
            assert resolve_pre_tool_block(tool, {"task_id": "t_1"}) is None, tool
        # A guard that actually answers still applies to lifecycle tools.
        assert resolve_pre_tool_block("kanban_comment", {"task_id": "t_1"}) == "guard said no"
    finally:
        hold.set()


def test_pre_tool_call_raising_guard_still_blocks_kanban_lifecycle_tools(monkeypatch):
    """Only skip/timeout fails open: a guard that raised still vetoes a lifecycle tool."""
    import hermes_cli.plugins as plugins_mod

    def raising_policy(**_kwargs):
        raise RuntimeError("policy backend down")

    mgr = PluginManager()
    mgr._hooks["pre_tool_call"] = [raising_policy]
    monkeypatch.setattr(plugins_mod, "_plugin_manager", mgr)
    assert resolve_pre_tool_block("kanban_complete", {"task_id": "t_1"}) is not None
