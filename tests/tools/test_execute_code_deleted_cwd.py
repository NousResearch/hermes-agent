"""execute_code after a working directory was deleted, through real tool dispatch."""

import json
import os
import re
import shlex
import shutil

import pytest

from model_tools import handle_function_call
from tests.tools._child_env_fixtures import child_env  # the fixture, taken by name below

_PRINT_CWD = {"code": "import os; print(os.getcwd())"}


def _directory_the_notice_names(notice):
    """Where the notice says the script ran (compared as a file: macOS spells its temp dir two ways)."""
    return re.search(r"this script ran in (.+) instead,", notice).group(1)


def _execute_code(task_id):
    result = json.loads(handle_function_call("execute_code", _PRINT_CWD, task_id=task_id, session_id=task_id))
    assert result.get("status") == "success", result
    return result, result["output"].strip()


@pytest.mark.platforms("posix")
@pytest.mark.usefixtures("child_env")
def test_execute_code_still_runs_and_says_where_after_the_launch_directory_is_deleted(tmp_path, monkeypatch):
    launch = tmp_path / "launch-dir-gone"
    launch.mkdir()
    monkeypatch.setenv("TERMINAL_CWD", str(launch))
    monkeypatch.chdir(launch)  # teardown puts the runner back in a directory that exists
    shutil.rmtree(launch)

    result, ran_in = _execute_code("launch-gone")

    assert os.path.isdir(ran_in)
    assert "launch-dir-gone" in result["cwd_fallback"]
    assert os.path.samefile(_directory_the_notice_names(result["cwd_fallback"]), ran_in)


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
