"""write_file's stale-write refusal names its cause and a recovery that works.

Models answered the old refusal by resending the same payload, or by deleting, moving or
copying the file aside so the next write looked like a new file. The refusal now says which
of the causes fired (never read, read only through an offset/limit window, changed on disk
since the read) and what clears it, and that neither of those detours is the way out.
"""

import json
import os
import subprocess
import sys

from tools.file_tools import clear_file_ops_cache
from tools.registry import registry


def _call(name, path, task_id, **arguments):
    result = registry.dispatch(name, {"path": str(path), **arguments}, task_id=task_id)
    assert isinstance(result, str)
    return json.loads(result)


def _refused(path, task_id):
    refused = _call("write_file", path, task_id, content="replacement\n")
    assert refused.get("stale_write_blocked"), refused
    return refused["error"]


def _assert_recovery_tail(error):
    assert "NOT modified" in error
    assert "Sending the same write_file call again will be refused" in error
    assert "rm/mv/cp" in error
    assert "patch" in error


def test_unread_existing_file_names_the_cause_and_the_full_read(tmp_path):
    path = tmp_path / "bot.js"
    path.write_text("const BOT = null;\n", encoding="utf-8")   # a stub made outside the file tools
    task = "refusal-guidance-unread"
    try:
        error = _refused(path, task)
        assert "has not read it" in error, error
        assert "terminal command" in error, error
        assert "read_file without offset/limit" in error, error
        _assert_recovery_tail(error)

        _call("read_file", path, task)
        written = _call("write_file", path, task, content="const BOT = {};\n")
        assert not written.get("stale_write_blocked") and "error" not in written, written
    finally:
        clear_file_ops_cache(task)


def test_windowed_read_names_pagination_and_the_unpaged_read(tmp_path):
    path = tmp_path / "HANDOFF.md"
    path.write_text("".join(f"- item {i}\n" for i in range(18)), encoding="utf-8")
    task = "refusal-guidance-window"
    try:
        _call("read_file", path, task, offset=1, limit=5)
        error = _refused(path, task)
        assert "offset/limit pagination" in error, error
        assert "without offset/limit" in error, error
        _assert_recovery_tail(error)

        _call("read_file", path, task)
        written = _call("write_file", path, task, content="- done\n")
        assert not written.get("stale_write_blocked") and "error" not in written, written
    finally:
        clear_file_ops_cache(task)


def test_window_covering_every_line_is_a_whole_read(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text('{\n  "name": "x"\n}\n', encoding="utf-8")
    task = "refusal-guidance-wide-window"
    try:
        _call("read_file", path, task, offset=1, limit=3)
        written = _call("write_file", path, task, content='{"name": "y"}\n')
        assert not written.get("stale_write_blocked") and "error" not in written, written
    finally:
        clear_file_ops_cache(task)


def test_edit_by_a_script_after_the_read_names_the_disk_change(tmp_path):
    path = tmp_path / "daram.txt"
    path.write_text("first draft\n", encoding="utf-8")
    task = "refusal-guidance-disk-change"
    try:
        _call("read_file", path, task)
        # An in-place edit by a script the agent ran in the terminal.
        subprocess.run([sys.executable, "-c", f"open({str(path)!r}, 'a').write('script line\\n')"], check=True)
        os.utime(path, (1, 1))   # a different mtime even on a coarse-mtime filesystem
        error = _refused(path, task)
        assert "modified since you last read it" in error, error
        assert "terminal command" in error, error
        assert "read_file without offset/limit" in error, error
        _assert_recovery_tail(error)
        assert path.read_text(encoding="utf-8") == "first draft\nscript line\n"
    finally:
        clear_file_ops_cache(task)
