"""``search_files`` after the session's working directory was deleted (a removed git worktree).

Driven through the tool registry on a real local terminal: ``terminal`` cds into a fresh
directory, the directory is removed, then ``search_files`` runs. A search whose path does not
depend on that directory must answer; a relative one is refused with the reason and is never
resolved against some other directory.
"""

import json
import shlex
import shutil
from pathlib import Path

import pytest

from model_tools import handle_function_call
from terminal_backends.lifecycle import cleanup_vm

pytestmark = pytest.mark.platforms("posix")  # the native rg lane is POSIX-only

_TASK = "search-dead-session-cwd"


def _call(name, **args):
    return json.loads(handle_function_call(name, args, task_id=_TASK, session_id=_TASK))


@pytest.fixture
def deleted_session_cwd(tmp_path, monkeypatch):
    """``(gone, kept)``: the session sits in ``gone``, which no longer exists; ``kept`` holds a match."""
    from tools.file_tools import _get_file_ops

    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    home = tmp_path / "home"  # ``~`` probes stay out of the home of whoever runs the suite
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    kept = tmp_path / "kept"
    kept.mkdir()
    (kept / "needle.txt").write_text("NEEDLE kept\n")
    (kept / "notes.txt").mkdir()  # a filename search also lists matching directories
    gone = tmp_path / "proj" / "gone"
    gone.mkdir(parents=True)
    (tmp_path / "proj" / "needle.txt").write_text("NEEDLE one level up\n")
    try:
        assert _call("terminal", command=f"cd {shlex.quote(str(gone))}")["exit_code"] == 0
        if not _get_file_ops(_TASK)._has_command("rg"):
            pytest.skip("the native search lane requires ripgrep in the search environment")
        # Like any session that searched before its directory went away: ``find`` is already looked up.
        assert len(_call("search_files", pattern="*.txt", target="files", path=str(kept))["files"]) == 2
        shutil.rmtree(gone)
        yield gone, kept
    finally:
        cleanup_vm(_TASK)


def test_absolute_search_answers_and_relative_search_says_why(deleted_session_cwd):
    gone, kept = deleted_session_cwd
    hit = str(kept / "needle.txt")

    content = _call("search_files", pattern="NEEDLE", path=str(kept))
    assert content.get("total_count") == 1 and hit in json.dumps(content), content
    files = _call("search_files", pattern="*.txt", target="files", path=str(kept), limit=40)
    assert sorted(files.get("files", [])) == [hit, str(kept / "notes.txt")], files

    # ``needle.txt`` also exists one level up: a fallback to the nearest ancestor would search it.
    for relative in (".", "needle.txt"):
        refused = _call("search_files", pattern="NEEDLE", path=relative)
        assert refused.get("total_count") == 0 and "one level up" not in json.dumps(refused), refused
        assert str(gone) in refused["error"] and "absolute path" in refused["error"], refused


def test_home_relative_search_answers_in_a_deleted_session_cwd(deleted_session_cwd, tmp_path):
    """``~`` is expanded by asking the backend for ``$HOME``; that lookup needs no session directory."""
    home = Path(_call("terminal", command="echo $HOME", workdir=str(tmp_path))["output"].strip())
    # The session may still carry an earlier test's HOME; either way it is a pytest temp home.
    assert tmp_path.parent in home.parents and home.name == "home", home
    probe = home / "needle_at_home.txt"
    probe.write_text("NEEDLE at home\n")
    found = _call("search_files", pattern="NEEDLE", path=f"~/{probe.name}")
    assert found.get("total_count") == 1 and str(probe) in json.dumps(found), found
