"""A write guard refusal must survive result pruning (#173351)."""

import json

import pytest

from agent.context_compressor import _PRUNE_MIN_CHARS, _summarize_tool_result
from agent.file_safety import get_write_denied_error
from tools.registry import tool_error


@pytest.mark.parametrize("tool", ["write_file", "patch"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_safe_root_refusal_survives_pruning(tmp_path, monkeypatch, tool, wrapped):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("HERMES_WRITE_SAFE_ROOT", str(workspace))
    denied = get_write_denied_error(str(tmp_path / "outside.txt"))
    assert denied and "HERMES_WRITE_SAFE_ROOT" in denied

    args = json.dumps({"path": "outside.txt"})
    result = tool_error(denied) if wrapped else denied
    summary = _summarize_tool_result(tool, args, result)
    assert summary == f"[{tool}] `outside.txt` BLOCKED, not run"
    assert len(summary) < _PRUNE_MIN_CHARS


def test_quoted_refusal_in_tool_output_is_not_a_guard():
    summary = _summarize_tool_result("read_file", '{"path": "log"}', "Write denied: example")
    assert "BLOCKED" not in summary
