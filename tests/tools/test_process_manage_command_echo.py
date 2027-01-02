"""``process_manage`` must not re-send a long launch command on every poll, wait and kill: the
model already has it, and each copy stays in history. ``log`` still returns it whole."""
import json

import pytest

import terminal_backends.process_registry as pr_module
from terminal_backends.process_registry import ProcessRegistry, ProcessSession
from tools import process_manage_tool

_LONG = "python - <<'PY'\n" + "\n".join(f"value_{i} = {i} * 2" for i in range(200)) + "\nPY"


@pytest.fixture()
def registry(monkeypatch):
    reg = ProcessRegistry()
    monkeypatch.setattr(pr_module, "process_registry", reg)
    monkeypatch.setattr(process_manage_tool, "process_registry", reg)
    return reg


def _call(registry, action: str, command: str) -> str:
    """Run the real tool handler on an already-exited process launched with *command*."""
    session = ProcessSession(id="proc_echo", command=command, exited=True, exit_code=0, output_buffer="DONE\n")
    registry._finished[session.id] = session
    result = json.loads(process_manage_tool._handle_process({"action": action, "session_id": session.id}))
    return result["command"]


@pytest.mark.parametrize("action", ["poll", "wait", "kill"])
def test_status_actions_bound_the_launch_command_and_log_keeps_it(registry, action):
    echoed = _call(registry, action, _LONG)
    assert len(echoed) < len(_LONG) / 4
    assert echoed.startswith(_LONG[:80])
    assert echoed.endswith("; action='log' shows the full command]")  # says where the rest is
    assert _call(registry, "log", _LONG) == _LONG
    assert _call(registry, action, "echo hello") == "echo hello"
