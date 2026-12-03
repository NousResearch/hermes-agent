"""write_file's whole-file overwrite guard on a backend whose files the host also sees.

A terminal backend that does not declare ``uses_host_filesystem`` (SSH, a bubblewrap-style
sandbox) runs every file tool through ``env.execute``. When that backend reaches the same
files the host sees at the same path (SSH to the same machine, a sandbox binding host paths
1:1), the write guard judges the target through the host path, so the read side has to
record a whole-file read the same way. Before the fix no read ever did: every read was
stamped partial and the next overwrite was refused as "last read with offset/limit
pagination", even right after reading the whole file, until the model deleted or moved the
file aside. A read still counts only when the lines it returned are the lines on disk.
"""

import json
import os

import pytest

from tools import terminal_tool
from terminal_backends.local import LocalEnvironment
from tools.file_tools import clear_file_ops_cache
from tools.registry import registry

pytestmark = pytest.mark.platforms("posix")


class _SamePathEnv(LocalEnvironment):
    """Commands see the host's files at the same paths, but the file tools must go through
    ``execute`` (the shape of an SSH backend pointed at this machine)."""

    uses_host_filesystem = False

    def __init__(self, cwd: str):
        super().__init__(cwd=cwd, timeout=30, persistent=False)


class _SkewedViewEnv(_SamePathEnv):
    """The backend's copy of ``seen.txt`` differs from the host file at that path."""

    def execute(self, command, cwd="", **kwargs):
        return super().execute(command.replace("seen.txt", "shadow.txt"), cwd=cwd, **kwargs)


def _dispatch(name, task_id, **arguments):
    return json.loads(registry.dispatch(name, arguments, task_id=task_id))


def _env_fixture(env_cls, tmp_path, monkeypatch, request):
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ", raising=False)
    env = env_cls(str(tmp_path))
    task_id = f"backend-view-{request.node.name}"
    monkeypatch.setitem(terminal_tool._active_environments, terminal_tool._resolve_container_task_id(task_id), env)
    return env, task_id


@pytest.fixture
def same_path(tmp_path, monkeypatch, request):
    env, task_id = _env_fixture(_SamePathEnv, tmp_path, monkeypatch, request)
    yield tmp_path, task_id
    clear_file_ops_cache()
    env.cleanup()


def _write(task, path, content):
    return _dispatch("write_file", task, path=str(path), content=content)


@pytest.mark.parametrize("read_args", [
    {},                               # the default window
    {"offset": 1, "limit": 50},       # an explicit window wider than the file
    {"offset": 0, "limit": 3},        # offset <= 1 and the window ends exactly on the last line
])
def test_whole_file_read_through_the_backend_allows_the_overwrite(same_path, read_args):
    root, task = same_path
    target = root / "notes.md"
    target.write_text("one\ntwo\nthree\n", encoding="utf-8")

    read = _dispatch("read_file", task, path=str(target), **read_args)
    assert "three" in read.get("content", ""), read

    written = _write(task, target, "rewritten\n")
    assert not written.get("stale_write_blocked") and "error" not in written, written
    assert target.read_text(encoding="utf-8") == "rewritten\n"


def test_contiguous_pages_through_the_backend_count_as_a_whole_read(same_path):
    root, task = same_path
    target = root / "paged.js"
    target.write_text("".join(f"line {i}\n" for i in range(1, 11)), encoding="utf-8")

    _dispatch("read_file", task, path=str(target), limit=4)
    refused = _write(task, target, "x\n")
    assert refused.get("stale_write_blocked"), refused

    _dispatch("read_file", task, path=str(target), offset=5, limit=3)
    _dispatch("read_file", task, path=str(target), offset=8)
    written = _write(task, target, "rewritten\n")
    assert not written.get("stale_write_blocked") and "error" not in written, written


def test_full_read_after_a_partial_read_clears_the_refusal(same_path):
    """The reported loop: a windowed read, a refusal, a full read, then the same refusal again."""
    root, task = same_path
    target = root / "balance.js"
    target.write_text("".join(f"const k{i} = {i};\n" for i in range(80)), encoding="utf-8")

    _dispatch("read_file", task, path=str(target), limit=5)
    assert _write(task, target, "// v2\n").get("stale_write_blocked")

    _dispatch("read_file", task, path=str(target))
    written = _write(task, target, "// v2\n")
    assert not written.get("stale_write_blocked") and "error" not in written, written
    assert target.read_text(encoding="utf-8") == "// v2\n"


def test_patch_after_a_whole_read_through_the_backend_warns_about_nothing(same_path):
    root, task = same_path
    target = root / "game.js"
    target.write_text("let a = 1;\nlet b = 2;\n", encoding="utf-8")

    _dispatch("read_file", task, path=str(target))
    patched = _dispatch("patch", task, path=str(target), old_string="b = 2", new_string="b = 3")
    assert patched.get("success"), patched
    assert "_warning" not in patched, patched


def test_the_guard_still_refuses_what_the_backend_read_did_not_show(same_path):
    root, task = same_path
    target = root / "stub.js"
    target.write_text("const BOT = null;\n", encoding="utf-8")

    never_read = _write(task, target, "const BOT = {};\n")
    assert never_read.get("stale_write_blocked"), never_read

    big = root / "big.txt"
    big.write_text("".join(f"row {i}\n" for i in range(30)), encoding="utf-8")
    _dispatch("read_file", task, path=str(big), offset=1, limit=10)
    _dispatch("read_file", task, path=str(big), offset=20)   # lines 11-19 never shown
    assert _write(task, big, "x\n").get("stale_write_blocked")

    _dispatch("read_file", task, path=str(target))
    # A terminal command edits the file after the read: the read no longer describes it.
    env_result = terminal_tool._active_environments[terminal_tool._resolve_container_task_id(task)].execute(
        f"printf 'const BOT = 1;\\n' > {target}")
    assert env_result.get("returncode", 0) == 0, env_result
    os.utime(target, (1, 1))   # a different mtime even on a coarse-mtime filesystem
    edited = _write(task, target, "const BOT = {};\n")
    assert edited.get("stale_write_blocked"), edited
    assert target.read_text(encoding="utf-8") == "const BOT = 1;\n"


def test_backend_view_that_differs_from_the_host_file_is_not_a_full_read(tmp_path, monkeypatch, request):
    env, task = _env_fixture(_SkewedViewEnv, tmp_path, monkeypatch, request)
    try:
        (tmp_path / "seen.txt").write_text("host line\n", encoding="utf-8")
        (tmp_path / "shadow.txt").write_text("backend line\n", encoding="utf-8")

        read = _dispatch("read_file", task, path=str(tmp_path / "seen.txt"))
        assert "backend line" in read.get("content", ""), read
        refused = _write(task, tmp_path / "seen.txt", "x\n")
        assert refused.get("stale_write_blocked"), refused
        assert (tmp_path / "seen.txt").read_text(encoding="utf-8") == "host line\n"
    finally:
        clear_file_ops_cache()
        env.cleanup()
