"""Native Windows read_file must agree with the real Git Bash view of a file."""

import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from terminal_backends.local import LocalEnvironment
from tools import terminal_tool
from tools.builtin.files.operations import Shell, ShellFileOperations
from tools.builtin.files.tool import clear_file_ops_cache
from tools.registry import registry

pytestmark = pytest.mark.platforms("windows")


def test_windows_registry_reads_match_git_bash_without_shell(tmp_path, monkeypatch):
    root = tmp_path / "working folder"
    root.mkdir()
    monkeypatch.setenv("TERMINAL_ENV", "local")
    env = LocalEnvironment(cwd=str(tmp_path), timeout=30, persistent=False)
    task = "windows-display"
    monkeypatch.setitem(
        terminal_tool._active_environments,
        terminal_tool._resolve_container_task_id(task),
        env,
    )
    terminal_tool.record_session_cwd(task, str(root))

    def read(path, **kwargs):
        raw = registry.dispatch("read_file", {"path": path, **kwargs}, task_id=task)
        assert isinstance(raw, str)
        result = json.loads(raw)
        assert "error" not in result, result
        return result

    target = root / "what's here.txt"
    target.write_bytes("one\r\nλ雪🙂\r\nthree\nfour".encode())
    (root / "empty.txt").write_bytes(b"")
    drive = target.drive[0].lower()
    msys = f"/{drive}{target.as_posix()[2:]}"

    def pages():
        return [
            read(target.name, limit=2),
            read(msys, offset=2, limit=2),
            read(str(target), offset=-2),
            read("empty.txt"),
        ]

    try:
        with patch.object(env, "execute", wraps=env.execute) as execute:
            monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
            shell = pages()
            assert execute.call_count >= len(shell)
            assert "λ雪🙂" in shell[0]["content"]
            assert "four" in shell[2]["content"]
            clear_file_ops_cache(task)
            terminal_tool.record_session_cwd(task, str(root))
            execute.reset_mock()
            monkeypatch.delenv("HERMES_NATIVE_FILE_READ")
            assert pages() == shell
            assert not execute.called
    finally:
        terminal_tool.clear_session_cwd(task)
        clear_file_ops_cache(task)
        env.cleanup()


def test_confined_windows_read_uses_backend_even_when_host_file_exists(
    tmp_path, monkeypatch
):
    class Confined(LocalEnvironment):
        uses_host_filesystem = False

    path = tmp_path / "inside.txt"
    path.write_text("host", encoding="utf-8")
    env = Confined(cwd=str(tmp_path), timeout=30, persistent=False)
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ", raising=False)
    try:
        with patch.object(
            env, "execute", return_value={"output": "", "returncode": 1}
        ) as execute:
            result = ShellFileOperations(env).read_file(str(path))
            assert execute.called
            assert "host" not in (result.content or "")
    finally:
        env.cleanup()


@pytest.mark.parametrize(
    "path",
    [
        r"C:relative",
        "/tmp/file",
        r"\\server\share\file",
        r"\\?\C:\file",
        r"C:\file:stream",
        r"C:\NUL",
    ],
)
def test_ambiguous_paths_stay_with_backend(path, monkeypatch):
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ", raising=False)
    shell = Shell(SimpleNamespace(uses_host_filesystem=True))
    assert not shell.native_read_enabled(display_path=path)
    assert not shell.native_read_enabled()


def test_unverified_read_does_not_hide_same_size_external_edit(tmp_path, monkeypatch):
    # The Windows tracker can refuse a version when path and handle timestamps disagree.
    monkeypatch.setattr("tools.builtin.files.tool._file_version", lambda path: None)
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ", raising=False)
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    target = tmp_path / "changing.txt"
    target.write_bytes(b"first\n")
    stamp = target.stat()
    task = "windows-unverified"

    def read():
        raw = registry.dispatch("read_file", {"path": str(target)}, task_id=task)
        assert isinstance(raw, str)
        return json.loads(raw)["content"]

    try:
        assert "first" in read()
        target.write_bytes(b"other\n")
        os.utime(target, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        assert "other" in read()
    finally:
        clear_file_ops_cache(task)


def test_long_windows_path_falls_back_to_shell(monkeypatch):
    """P2: drive paths >= 260 UTF-16 code units stay on the shell reader."""
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ", raising=False)
    shell = Shell(SimpleNamespace(uses_host_filesystem=True))
    short_path = "C:\\" + "a" * 200
    long_path = "C:\\" + "a" * 257  # 260 UTF-16 code units
    assert shell.native_read_enabled(display_path=short_path)
    assert not shell.native_read_enabled(display_path=long_path)


def test_windows_native_read_allows_concurrent_replace_and_delete(tmp_path):
    """P2: open_native_read uses FILE_SHARE_DELETE so concurrent rename/unlink succeeds while reading."""
    from tools.builtin.files.native_io import open_native_read

    target = tmp_path / "live.txt"
    moved = tmp_path / "moved.txt"
    replacement = tmp_path / "next.txt"
    target.write_bytes(b"old\n")
    replacement.write_bytes(b"new\n")
    with open_native_read(str(target)) as fh:
        assert fh.read(2) == b"ol"
        # Rename-aside + replace and unlink both fail with WinError 32 on plain open(..., "rb").
        os.rename(target, moved)
        os.replace(replacement, target)
        os.unlink(moved)
        assert fh.read() == b"d\n"
    assert target.read_bytes() == b"new\n"
