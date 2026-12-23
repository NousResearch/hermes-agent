"""Windows local editing I/O regressions for #160925."""

import ctypes
import json
import ntpath
import stat

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files import native, operations
from tools.builtin.files import tool as file_tool
from tools.builtin.files.operations import Shell
from tools.registry import registry


@pytest.fixture
def local_rounds(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", tmp_path.as_posix())
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ", raising=False)
    ops = file_tool._get_file_ops(tmp_path.name)
    assert type(ops.env) is LocalEnvironment and ops.shell.host_fs
    rounds = []
    run = Shell.run

    def observe(self, command, *args, **kwargs):
        rounds.append(kwargs.get("stdin_data"))
        return run(self, command, *args, **kwargs)

    monkeypatch.setattr(Shell, "run", observe)
    return ops, rounds


@pytest.fixture(params=["host-capability", "without-isreserved"])
def native_edit_available(request, monkeypatch):
    if request.param == "without-isreserved":
        monkeypatch.delattr(ntpath, "isreserved", raising=False)
    return hasattr(ntpath, "isreserved")


def _assert_edit_rounds(rounds, payload, native_edit_available):
    if native_edit_available:
        assert rounds == []
    else:
        assert [item for item in rounds if item is not None] == [payload]
        assert len(rounds) > 1


def _patch(path, task_id, mode):
    path = path.as_posix()
    args = {"path": path, "old_string": "old value", "new_string": "new value"}
    if mode == "v4a":
        args = {"patch": f"*** Begin Patch\n*** Update File: {path}\n@@\n-old value\n+new value\n*** End Patch"}
    result = registry.dispatch("patch", args, task_id=task_id)
    assert isinstance(result, str)
    return json.loads(result)


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("mode", ["replace", "v4a"])
def test_windows_regular_edit_never_starts_the_shell(tmp_path, local_rounds, mode, native_edit_available):
    _, rounds = local_rounds
    path = tmp_path / "edit with spaces.txt"
    initial = b"\xef\xbb\xbfbefore\r\nold value\r\n" + b"a" * 1024 + b"\xff"
    expected = initial.replace(b"old value", b"new value")
    path.write_bytes(initial)
    result = _patch(path, tmp_path.name, mode)
    assert result.get("success"), result
    assert path.read_bytes() == expected
    _assert_edit_rounds(rounds, expected.decode("utf-8", "surrogateescape"), native_edit_available)


@pytest.mark.platforms("windows")
def test_windows_emulated_msys_link_preserves_shell_identity(tmp_path, local_rounds):
    ops, rounds = local_rounds
    target = tmp_path / "target.txt"
    target.write_bytes(b"old value\n")
    link = tmp_path / "link.txt"
    quoted = ops.shell.quote(link.as_posix())
    reply = ops.shell.run(f"MSYS=winsymlinks:sys ln -s target.txt {quoted} && test -L {quoted}",
                          cwd=tmp_path.as_posix())
    assert reply.exit_code == 0, reply.stdout
    entry = link.lstat()
    assert entry.st_file_attributes & stat.FILE_ATTRIBUTE_SYSTEM
    assert not entry.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
    link_bytes = link.read_bytes()
    rounds.clear()

    result = _patch(link, tmp_path.name, "replace")
    assert result.get("success"), result
    assert target.read_bytes() == b"new value\n"
    assert link.read_bytes() == link_bytes
    assert len(rounds) > 1


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("mode", ["replace", "v4a"])
def test_windows_edit_follows_msys_shortcut_swapped_in_after_first_read(
    tmp_path, local_rounds, monkeypatch, mode,
):
    ops, rounds = local_rounds
    target = tmp_path / "target.txt"
    path = tmp_path / "edit.txt.lnk"
    staged = tmp_path / "staged.lnk"
    for item in (target, path):
        item.write_bytes(b"old value\n")
    reply = ops.shell.run("MSYS=winsymlinks:lnk ln -s target.txt staged && test -L staged",
                          cwd=tmp_path.as_posix())
    assert reply.exit_code == 0, reply.stdout
    entry = staged.lstat()
    assert stat.S_ISREG(entry.st_mode)
    assert entry.st_file_attributes & stat.FILE_ATTRIBUTE_READONLY
    assert not entry.st_file_attributes & (stat.FILE_ATTRIBUTE_SYSTEM | stat.FILE_ATTRIBUTE_REPARSE_POINT)
    shortcut = staged.read_bytes()
    rounds.clear()

    method = "read_file_raw" if mode == "v4a" else "_read_exact_bytes"
    read = getattr(ops, method)

    def swap_after_read(*args, **kwargs):
        result = read(*args, **kwargs)
        if staged.exists():
            staged.replace(path)
        return result

    monkeypatch.setattr(ops, method, swap_after_read)
    result = _patch(path, tmp_path.name, mode)
    assert result.get("success"), (result, target.read_bytes(), path.read_bytes() == shortcut)
    assert target.read_bytes() == b"new value\n"
    assert path.read_bytes() == shortcut
    assert len(rounds) > 1


@pytest.mark.platforms("windows")
def test_windows_edit_native_opt_out(tmp_path, local_rounds, monkeypatch):
    _, rounds = local_rounds
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "off")
    path = tmp_path / "opt-out.txt"
    path.write_bytes(b"old value\n")
    result = _patch(path, tmp_path.name, "replace")
    assert result.get("success"), result
    assert path.read_bytes() == b"new value\n"
    assert len(rounds) > 1


@pytest.mark.platforms("windows")
def test_windows_v4a_admits_at_limit_but_refuses_oversize_and_binary(
    tmp_path, local_rounds, monkeypatch, native_edit_available,
):
    _, rounds = local_rounds
    monkeypatch.setattr(operations, "_RAW_READ_MAX_BYTES", 10)
    path = tmp_path / "bounded.txt"
    for raw, error in [(b"old value\n!", "too large"), (b"old\x00value\n", "Binary file")]:
        path.write_bytes(raw)
        result = _patch(path, tmp_path.name, "v4a")
        assert error in result.get("error", ""), result
        assert path.read_bytes() == raw
        assert all(item is None for item in rounds)
        assert bool(rounds) is not native_edit_available
        rounds.clear()
    path.write_bytes(b"old value\n")
    result = _patch(path, tmp_path.name, "v4a")
    assert result.get("success"), result
    assert path.read_bytes() == b"new value\n"
    _assert_edit_rounds(rounds, "new value\n", native_edit_available)


@pytest.mark.platforms("windows")
def test_windows_edit_refuses_a_post_write_hash_mismatch(
    tmp_path, local_rounds, monkeypatch, native_edit_available,
):
    _, rounds = local_rounds
    path = tmp_path / "corrupted.txt"
    path.write_bytes(b"old value\n")
    run = Shell.run

    def corrupt_after_write(self, command, *args, **kwargs):
        result = run(self, command, *args, **kwargs)
        if kwargs.get("stdin_data") is not None and result.exit_code == 0:
            path.write_bytes(b"unexpected bytes\n")
        return result

    write = native.atomic_write

    def corrupt_after_native_write(target, data):
        error = write(target, data)
        path.write_bytes(b"unexpected bytes\n")
        return error

    monkeypatch.setattr(Shell, "run", corrupt_after_write)
    monkeypatch.setattr(native, "atomic_write", corrupt_after_native_write)
    result = _patch(path, tmp_path.name, "replace")
    assert not result.get("success")
    assert "hash differs" in result.get("error", ""), result
    assert path.read_bytes() == b"unexpected bytes\n"
    _assert_edit_rounds(rounds, "new value\n", native_edit_available)
    if not native_edit_available:
        assert rounds[-1] is None  # The shell hash check still runs after writing.


def _write(path, content, task_id):
    result = registry.dispatch("write_file", {"path": path.as_posix(), "content": content}, task_id=task_id)
    assert isinstance(result, str)
    return json.loads(result)


@pytest.mark.platforms("windows")
def test_windows_write_new_then_overwrite_never_starts_the_shell(tmp_path, local_rounds):
    _, rounds = local_rounds
    path = tmp_path / "new file é.txt"
    assert not _write(path, "one\ntwo\n", tmp_path.name).get("error")
    assert path.read_bytes() == b"one\ntwo\n"
    path.write_bytes(b"\xef\xbb\xbfold\r\nlines\r\n")  # BOM and CRLF survive an overwrite
    assert not _write(path, "new\nlines\n", tmp_path.name).get("error")
    assert path.read_bytes() == b"\xef\xbb\xbfnew\r\nlines\r\n"
    assert rounds == []
    assert not list(tmp_path.glob(".hermes-tmp.*"))


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("flag", [stat.FILE_ATTRIBUTE_READONLY, stat.FILE_ATTRIBUTE_SYSTEM])
def test_windows_edit_under_a_flagged_directory_never_starts_the_shell(
    tmp_path, local_rounds, flag, native_edit_available,
):
    # C:\Users is READONLY on a stock Windows, and so is any folder with a desktop.ini.
    _, rounds = local_rounds
    folder = tmp_path / "flagged"
    folder.mkdir()
    path = folder / "edit.txt"
    path.write_bytes(b"old value\n")
    set_attributes = ctypes.windll.kernel32.SetFileAttributesW
    assert set_attributes(str(folder), flag)
    try:
        assert folder.stat().st_file_attributes & flag
        result = _patch(path, tmp_path.name, "replace")
    finally:
        set_attributes(str(folder), stat.FILE_ATTRIBUTE_NORMAL)
    assert result.get("success"), result
    assert path.read_bytes() == b"new value\n"
    _assert_edit_rounds(rounds, "new value\n", native_edit_available)


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("suffix", [".lnk", ".exe"])
def test_windows_write_leaves_msys_suffix_aliases_to_the_shell(tmp_path, local_rounds, suffix):
    # Git Bash answers a missing ``tool`` with ``tool.lnk`` / ``tool.exe``; only it knows which file is meant.
    _, rounds = local_rounds
    (tmp_path / f"tool{suffix}").write_bytes(b"other")
    _write(tmp_path / "tool", "text\n", tmp_path.name)
    assert rounds


@pytest.mark.platforms("windows")
def test_windows_write_into_missing_directory_uses_the_shell(tmp_path, local_rounds):
    _, rounds = local_rounds
    path = tmp_path / "a" / "b" / "deep.txt"
    assert not _write(path, "deep\n", tmp_path.name).get("error")
    assert path.read_bytes() == b"deep\n"
    assert rounds


@pytest.mark.platforms("windows")
def test_windows_failed_native_write_falls_back_to_the_shell(tmp_path, local_rounds, monkeypatch):
    ops, rounds = local_rounds
    monkeypatch.setattr(native, "atomic_write", lambda path, data: "Access is denied")
    path = tmp_path / "busy.txt"
    path.write_bytes(b"old\n")
    assert not ops.write_file(path.as_posix(), "new\n").error
    assert path.read_bytes() == b"new\n"
    assert [item for item in rounds if item is not None] == ["new\n"]


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("kind", ["sys", "lnk"])
def test_windows_read_follows_emulated_msys_links(tmp_path, local_rounds, kind):
    ops, _ = local_rounds
    (tmp_path / "target.txt").write_bytes(b"through the link\n")
    reply = ops.shell.run(f"MSYS=winsymlinks:{kind} ln -s target.txt link && test -L link", cwd=tmp_path.as_posix())
    assert reply.exit_code == 0, reply.stdout
    result = ops.read_file((tmp_path / "link").as_posix())
    assert not result.error and "through the link" in result.content
