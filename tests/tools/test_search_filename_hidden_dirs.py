"""A filename search lists what matches the pattern: never ``.git`` or another hidden directory.

Regression for #156629 and #140390, driven through the tool registry on a real local terminal
with the host's own ``find``. ``search_files(target="files")`` adds matching directories to
ripgrep's file list; when no directory matched, it listed the hidden directories instead.
"""

import json

import pytest

from model_tools import handle_function_call
from terminal_backends.lifecycle import cleanup_vm

pytestmark = pytest.mark.platforms("posix")  # the native rg lane is POSIX-only

_TASK = "search-filename-hidden-dirs"


def _file_search(pattern, root):
    args = {"pattern": pattern, "target": "files", "path": str(root)}
    return json.loads(handle_function_call("search_files", args, task_id=_TASK, session_id=_TASK))


def test_filename_search_lists_the_match_and_no_hidden_directory(tmp_path, monkeypatch):
    from tools.builtin.files.tool import _get_file_ops

    project = tmp_path / "project"
    if any(part.startswith(".") for part in (*project.parts, *project.resolve().parts)):
        # Below a dot-named directory another filter drops hidden results, with or without the bug.
        pytest.skip(f"the search root {project} has a dot-named ancestor, which hides this bug")
    (project / ".git" / "objects").mkdir(parents=True)
    (project / "src" / ".cache").mkdir(parents=True)
    note = project / "src" / "notes.txt"
    note.write_text("x")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    try:
        if not _get_file_ops(_TASK)._has_command("rg"):
            pytest.skip("directories are only added beside ripgrep's file list, and rg is missing")

        # No directory is named *.txt: the one matching file is the whole answer.
        found = _file_search("*.txt", project)
        assert found.get("files") == [str(note)], found
        assert found.get("total_count") == 1, found

        # A directory that does match is still listed.
        assert str(project / "src") in _file_search("sr*", project).get("files", [])
    finally:
        cleanup_vm(_TASK)
