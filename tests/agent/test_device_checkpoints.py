"""File checkpoints snapshot only the machine the edit lands on."""
from types import SimpleNamespace

import pytest

from agent.tool_executor import _ToolCallRef, _begin_tool_execution


class _Checkpoints:
    enabled = True

    def __init__(self):
        self.taken = []

    def ensure_checkpoint(self, working_dir, reason):
        self.taken.append((working_dir, reason))

    def get_working_dir_for_path(self, path):
        return str(path)


def _agent(tmp_path):
    return SimpleNamespace(quiet_mode=True, verbose_logging=False, tool_progress_callback=None,
                           tool_start_callback=None, _checkpoint_mgr=_Checkpoints(), _current_tool=None,
                           _touch_activity=lambda *_: None, log_prefix_chars=100)


@pytest.mark.parametrize("name,args", [
    ("write_file", {"path": "notes.txt", "content": "x"}),
    ("terminal", {"command": "rm -rf build"}),
])
def test_a_device_edit_never_snapshots_this_machine(tmp_path, monkeypatch, name, args):
    monkeypatch.chdir(tmp_path)
    agent = _agent(tmp_path)
    _begin_tool_execution(agent, _ToolCallRef(name, {**args, "device": "user"}, "t1", "c1", []), None)
    assert agent._checkpoint_mgr.taken == []
    _begin_tool_execution(agent, _ToolCallRef(name, args, "t1", "c2", []), None)
    assert agent._checkpoint_mgr.taken, "the same call on this machine is checkpointed"
