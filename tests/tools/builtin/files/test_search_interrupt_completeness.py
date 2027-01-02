"""Interrupted content-search output is partial, even below the page limit."""

import json

import pytest

from tests.tools.builtin.files.test_search import _rg_files_env
from tools.builtin.files import tool as file_tool
from tools.builtin.files.models import ExecuteResult
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.search import _FILE_ROW_MARK, _parse_search_output


@pytest.mark.parametrize("mode,row", [
    ("content", "./plain.py:1:hit\n"),
    ("files_only", _FILE_ROW_MARK + "./plain.py\n"),
    ("count", "./plain.py:1\n"),
])
@pytest.mark.parametrize("has_row", [False, True])
@pytest.mark.parametrize("exit_code,marker,reason", [
    (130, "\n[Command interrupted]", "search_interrupted"),
    (124, "\n[Command timed out after 60s]", "search_timeout"),
    (0, "", None),
])
def test_termination_preserves_rows_and_discloses_incompleteness(
    mode, row, has_row, exit_code, marker, reason,
):
    result = _parse_search_output(
        ExecuteResult(stdout=(row if has_row else "") + marker, exit_code=exit_code),
        mode, limit=50, offset=0, context=0,
    )
    output = result.to_dict()
    assert result.error is None
    assert result.total_count == int(has_row)
    if has_row:
        if mode == "content":
            assert [(m.path, m.line_number, m.content) for m in result.matches] == [
                ("./plain.py", 1, "hit"),
            ]
        elif mode == "files_only":
            assert result.files == ["./plain.py"]
        else:
            assert result.counts == {"./plain.py": 1}
    assert result.limit_reason == reason
    assert result.truncated is bool(reason)
    assert output.get("total_count_is_lower_bound", False) is bool(reason)


@pytest.mark.parametrize("engine", ["rg", "find"])
@pytest.mark.parametrize("path", ["/repo", "/repo /other"])
def test_interrupted_filename_search_keeps_its_rows_and_never_offers_a_next_page(engine, path, monkeypatch):
    """The files found before the interrupt are returned as partial, not dropped behind an error; there
    is no page after them to ask for, only a rerun."""
    def files_reply(_cmd):
        return {"output": "/repo/a.py\n\n[Command interrupted]", "returncode": 130}

    ops = ShellFileOperations(_rg_files_env(rg_path="/usr/bin/rg" if engine == "rg" else "", files_reply=files_reply))
    if engine == "find":
        monkeypatch.setattr(ops.shell, "has_command", lambda command, cwd=None: command == "find")
    monkeypatch.setattr(file_tool, "_get_file_ops", lambda *_a, **_k: ops)
    result = json.loads(file_tool.search_tool("*.py", path=path, target="files", task_id=f"interrupt-{engine}-{path}"))
    assert "error" not in result
    assert set(result["files"]) == {"/repo/a.py"}
    assert result["limit_reason"] == "search_interrupted" and result["truncated"] is True
    assert "complete" not in result and "offset=" not in result["_hint"]
