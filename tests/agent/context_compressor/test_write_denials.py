"""A write guard refusal must survive result pruning (#173351)."""

import json

import pytest

from agent.context_compressor import _PRUNE_MIN_CHARS, _summarize_tool_result
from agent.file_safety import get_write_denied_error
from terminal_backends.local import LocalEnvironment
from tools.builtin.files.models import WriteResult
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.v4a import OperationType, PatchOperation, apply_v4a_operations
from tools.registry import tool_error


@pytest.mark.parametrize(("tool", "verb"), [
    ("write_file", "Write"),
    ("patch", "Write"),
    ("patch", "Delete"),
    ("patch", "Move"),
])
@pytest.mark.parametrize("wrapped", [False, True])
def test_safe_root_refusal_survives_pruning(tmp_path, monkeypatch, tool, verb, wrapped):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("HERMES_WRITE_SAFE_ROOT", str(workspace))
    denied = get_write_denied_error(str(tmp_path / "outside.txt"), verb=verb, entry=verb != "Write")
    assert denied and "HERMES_WRITE_SAFE_ROOT" in denied

    args = json.dumps({"path": "outside.txt"})
    result = tool_error(denied) if wrapped else denied
    summary = _summarize_tool_result(tool, args, result)
    assert summary == f"[{tool}] `outside.txt` BLOCKED, not run"
    assert len(summary) < _PRUNE_MIN_CHARS
    if wrapped:
        with_hint = result + "\n\n[Subdirectory context discovered: sub/AGENTS.md]\nNotes."
        assert _summarize_tool_result(tool, args, with_hint) == summary


@pytest.mark.parametrize("operation", [OperationType.DELETE, OperationType.MOVE])
def test_patch_validation_refusal_survives_pruning(tmp_path, monkeypatch, operation):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("HERMES_WRITE_SAFE_ROOT", str(workspace))
    ops = ShellFileOperations(LocalEnvironment(cwd=str(workspace)), cwd=str(workspace))
    destination = str(workspace / "new.txt") if operation is OperationType.MOVE else None
    change = PatchOperation(operation, str(tmp_path / "outside.txt"), destination)
    result = apply_v4a_operations([change], ops)
    assert not result.success and "HERMES_WRITE_SAFE_ROOT" in (result.error or "")

    for suffix in ("", "\n\n[Subdirectory context discovered: sub/AGENTS.md]\nNotes."):
        summary = _summarize_tool_result("patch", "{}", json.dumps(result.to_dict()) + suffix)
        assert summary == "[patch] BLOCKED, not run"


@pytest.mark.parametrize("verb", ["Write", "Delete", "Move"])
def test_quoted_refusal_in_tool_output_is_not_a_guard(verb):
    summary = _summarize_tool_result("read_file", '{"path": "log"}', f"{verb} denied: example")
    assert "BLOCKED" not in summary


def test_partial_patch_failure_is_not_a_refusal():
    result = tool_error("Failed to move old.txt: Move denied: new.txt")
    summary = _summarize_tool_result("patch", "{}", result)
    assert "FAILED" in summary and "BLOCKED" not in summary


def test_patch_with_recorded_changes_is_not_a_refusal():
    result = tool_error("Move denied: new.txt", success=False, files_modified=["old.txt"])
    assert "not run" not in _summarize_tool_result("patch", "{}", result)


def test_write_guard_respects_the_recorded_effect():
    result = WriteResult(error="Write denied: outside.txt").to_dict()
    content = json.dumps(dict(result, resolved_path="outside.txt"))
    assert _summarize_tool_result("write_file", "{}", content) == "[write_file] BLOCKED, not run"
    uncertain = _summarize_tool_result("write_file", "{}", content, disposition="unknown")
    assert "effect unknown" in uncertain and "not run" not in uncertain
