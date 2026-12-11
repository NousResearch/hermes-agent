"""Batch dataset directories reach the terminal independently of custom images."""

import json
from unittest.mock import Mock

import batch_runner
from terminal_backends.lifecycle import cleanup_vm
from tools.terminal_tool import get_session_cwd, resolve_task_overrides, terminal_tool


def test_row_cwd_without_an_image_reaches_local_commands(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    (tmp_path / "marker").write_text("default", encoding="utf-8")
    observed = []

    def run(prompt, task_id):
        result = json.loads(terminal_tool(command="cat marker", task_id=task_id))
        observed.append(result["output"].strip())
        return {"messages": [], "completed": True, "api_calls": 1}

    agent = Mock()
    agent.run_conversation.side_effect = run
    agent._convert_to_trajectory_format.return_value = []
    monkeypatch.setattr(batch_runner, "AIAgent", Mock(return_value=agent))
    config = {"distribution": "minimal", "model": "test", "max_iterations": 1}
    try:
        for index, name in enumerate(("one", "two", "default")):
            row = {"prompt": "read the marker"}
            if name != "default":
                folder = tmp_path / name
                folder.mkdir()
                (folder / "marker").write_text(name, encoding="utf-8")
                row["cwd"] = str(folder)
            result = batch_runner._process_single_prompt(index, row, 0, config)
            assert result["success"], result
            assert resolve_task_overrides(f"task_{index}") == {}
            assert get_session_cwd(f"task_{index}") is None
        assert observed == ["one", "two", "default"]
    finally:
        cleanup_vm("default")


def test_failed_agent_setup_releases_row_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setattr(batch_runner, "AIAgent", Mock(side_effect=RuntimeError("setup failed")))
    config = {"distribution": "minimal", "model": "test", "max_iterations": 1}
    row = {"prompt": "test", "image": "example", "cwd": str(tmp_path)}
    result = batch_runner._process_single_prompt(3, row, 0, config)
    assert result["error"] == "setup failed"
    assert resolve_task_overrides("task_3") == {}
    assert get_session_cwd("task_3") is None
