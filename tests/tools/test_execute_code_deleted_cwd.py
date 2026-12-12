"""execute_code after a working directory was deleted, through real tool dispatch."""

import json
import os
import re
import shlex
import shutil

import pytest

from model_tools import handle_function_call
from terminal_backends.local import LocalEnvironment
from tests.tools._child_env_fixtures import child_env  # the fixture, taken by name below
from tools.mcp.transport import _interpolate_env_vars

_PRINT_CWD = {"code": "import os; print(os.getcwd())"}


@pytest.fixture(autouse=True)
def _own_terminal_environments(monkeypatch):
    """These tests leave a cached env whose cwd is deleted; keep it from later files in a pooled worker."""
    from terminal_backends.lifecycle import cleanup_vm
    from tools import terminal_tool
    from tools.builtin.files import tool as file_tools

    environments = {}
    monkeypatch.setattr(terminal_tool, "_active_environments", environments)
    monkeypatch.setattr(terminal_tool, "_session_cwd", {})
    monkeypatch.setattr(file_tools, "_file_ops_cache", {})
    yield
    for task_id in list(environments):
        cleanup_vm(task_id)


def _directory_the_notice_names(notice):
    """Where the notice says the script ran (compared as a file: macOS spells its temp dir two ways)."""
    return re.search(r"this script ran in (.+) instead,", notice).group(1)


def _execute_code(task_id):
    result = json.loads(handle_function_call("execute_code", _PRINT_CWD, task_id=task_id, session_id=task_id))
    assert result.get("status") == "success", result
    return result, result["output"].strip()


@pytest.mark.platforms("posix")
@pytest.mark.usefixtures("child_env")
def test_tools_still_answer_after_the_directory_hermes_was_started_in_is_deleted(tmp_path, monkeypatch):
    launch = tmp_path / "launch-dir-gone"
    launch.mkdir()
    (tmp_path / "note.txt").write_text("kept")  # the fixture's HOME is tmp_path
    monkeypatch.setenv("TERMINAL_CWD", str(launch))
    monkeypatch.chdir(launch)  # teardown puts the runner back in a directory that exists
    shutil.rmtree(launch)

    result, ran_in = _execute_code("launch-gone")

    assert os.path.isdir(ran_in)
    assert "launch-dir-gone" in result["cwd_fallback"]  # the configured directory is the one named
    assert "os.chdir()" in result["cwd_fallback"]  # the remedy that moves the next script everywhere
    assert os.path.samefile(_directory_the_notice_names(result["cwd_fallback"]), ran_in)

    # With nothing configured only the process's own directory is missing. The notice says so, and
    # the other readers of that directory answer from the home folder instead of raising.
    monkeypatch.delenv("TERMINAL_CWD")
    unnamed, _ = _execute_code("launch-gone-unnamed")
    assert "the directory it was started in" in unnamed["cwd_fallback"]
    read = json.loads(handle_function_call(
        "read_file", {"path": "note.txt"}, task_id="launch-gone-unnamed", session_id="launch-gone-unnamed"))
    assert "kept" in read.get("content", ""), read
    assert os.path.isabs(_interpolate_env_vars("${workspaceFolder}"))  # an MCP server's config
    assert os.path.isabs(LocalEnvironment(cwd="relative-project").cwd)  # a relative terminal.cwd


@pytest.mark.platforms("posix")
@pytest.mark.usefixtures("child_env")
def test_execute_code_names_both_directories_when_the_session_directory_is_gone(tmp_path):
    kept, gone = tmp_path / "session-dir-kept", tmp_path / "session-dir-gone"
    for task_id, directory in (("session-kept", kept), ("session-gone", gone)):
        directory.mkdir()
        moved = json.loads(handle_function_call(
            "terminal", {"command": f"cd {shlex.quote(str(directory))}"}, task_id=task_id, session_id=task_id))
        assert moved["exit_code"] == 0, moved
    shutil.rmtree(gone)

    live, live_cwd = _execute_code("session-kept")
    assert os.path.samefile(live_cwd, kept)
    assert "cwd_fallback" not in live

    dead, dead_cwd = _execute_code("session-gone")
    assert os.path.samefile(dead_cwd, tmp_path)  # the next rung, as before: TERMINAL_CWD
    assert "session-dir-gone" in dead["cwd_fallback"]
    assert os.path.samefile(_directory_the_notice_names(dead["cwd_fallback"]), dead_cwd)

    # The kernel is kept between calls: a script that moved itself is reported where it now runs.
    handle_function_call("execute_code", {"code": f"import os; os.chdir({str(kept)!r})"},
                         task_id="session-gone", session_id="session-gone")
    moved, moved_cwd = _execute_code("session-gone")
    assert os.path.samefile(moved_cwd, kept)
    assert os.path.samefile(_directory_the_notice_names(moved["cwd_fallback"]), kept)
