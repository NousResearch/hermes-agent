"""Read-only fast path on the real Windows local file backend."""

import json
import os
import subprocess
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files import models, operations, tool, tracking, windows_read

pytestmark = pytest.mark.platforms("windows")


@pytest.fixture
def ops(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "1")
    env = LocalEnvironment(cwd=str(tmp_path), persistent=False)
    yield operations.ShellFileOperations(env)
    env.cleanup()


def _msys(path):
    return f"/{path.drive[0].lower()}/{path.as_posix()[3:]}"


def _native_page(ops, path, **kwargs):
    with patch.object(ops.env, "execute", wraps=ops.env.execute) as execute:
        result = ops.read_file(path, **kwargs)
    execute.assert_not_called()
    return result


@pytest.mark.parametrize("spelling", ["drive", "forward", "msys", "relative"])
def test_local_page_uses_no_shell(ops, tmp_path, spelling):
    path = tmp_path / "é page.txt"
    path.write_bytes(b"first\r\nsecond\r\nthird")
    paths = {"drive": str(path), "forward": path.as_posix(), "msys": _msys(path), "relative": path.name}
    result = _native_page(ops, paths[spelling], offset=2, limit=1)
    assert result.error is None
    assert (result.content, result.total_lines, result.file_size, result.truncated) == ("2|second", 3, 20, True)
    assert result.hint.startswith("Use offset=3 ")


def test_read_tool_honors_existing_local_drive_aliases(ops, tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setattr(tool, "_get_file_ops", lambda *_: ops)
    path = tmp_path / "aliases.txt"
    path.write_bytes(b"same file\n")
    for prefix in ("", "/cygdrive", "/mnt"):
        with patch.object(ops.env, "execute", wraps=ops.env.execute) as execute:
            got = json.loads(tool.read_file_tool(prefix + _msys(path), task_id=f"alias-{prefix}"))
        assert got.get("content") == "1|same file", got
        execute.assert_not_called()


@pytest.mark.parametrize("body,expected", [
    (b"a\nb\n\nend", ["a", "b", "", "end"]),
    (b"a\r\nb\r\n\r\nend\r\n", ["a", "b", "", "end"]),
    (b"a\rb\r\n\nsecond\nlast\r", ["a\rb", "", "second", "last\r"]),
    (b"end\r", ["end\r"]),
])
def test_windows_pages_reassemble_lf_records(ops, tmp_path, body, expected):
    path = tmp_path / "newline.txt"
    path.write_bytes(body)
    seen = []
    for offset in range(1, len(expected) + 1):
        result = _native_page(ops, str(path), offset=offset, limit=1)
        assert result.error is None
        assert result.total_lines == len(expected)
        assert result.truncated == (offset < len(expected))
        if result.truncated:
            assert result.hint.startswith(f"Use offset={offset + 1} ")
        number, value = result.content.split("|", 1)
        assert int(number) == offset
        seen.append(value)
    assert seen == expected


def test_kill_switch_routes_same_mixed_newline_page_through_git_bash(ops, tmp_path, monkeypatch):
    path = tmp_path / "crlf.txt"
    path.write_bytes(b"one\rinside\r\ntwo\nthree\r")
    native = _native_page(ops, str(path), limit=3)
    assert (native.content, native.total_lines) == ("1|one\rinside\n2|two\n3|three\r", 3)
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", " OFF ")
    with patch.object(ops.env, "execute", wraps=ops.env.execute) as execute:
        shell = ops.read_file(str(path), limit=3)
    execute.assert_called_once()
    assert shell.to_dict() == native.to_dict()
    # Negative transport control: the native witness must reject this same valid page.
    with pytest.raises(AssertionError, match="Expected 'execute' to not have been called"):
        _native_page(ops, str(path), limit=3)


def test_shell_only_path_keeps_the_compound_probe(ops):
    # Model a successful compound reply without depending on the installed
    # Git Bash /etc/profile contents or on process startup diagnostics.
    with patch.object(ops, "_read_probe_cmd", wraps=ops._read_probe_cmd) as build:
        def reply(*_args, **_kwargs):
            sentinel = build.call_args.args[-1]
            return {"output": (sentinel + "\n").join(("4\n", "YWJjCg==\n", "abc\n", "1\n", "1\n", "0 0\n"))}

        with patch.object(ops.env, "execute", side_effect=reply) as execute:
            got = ops.read_file("/etc/profile", limit=2)
        execute.assert_called_once()
    assert (got.error, got.content, got.total_lines, got.file_size) == (None, "1|abc", 1, 4)


@pytest.mark.parametrize("path", [
    r"\\example.invalid\share\note.txt", r"\\?\C:\note.txt", r"C:note.txt", r"\note.txt",
    "note.txt:stream", "note.txt/", "note.txt/.", "dir/../note.txt",
    "/cygdrive/c/note.txt", "/mnt/c/note.txt", "NUL.txt", "COM1", "CON",
])
def test_ambiguous_names_stay_in_shell_without_native_open(ops, path):
    # No actual network access or device opens: only witness the transport choice.
    with patch.object(ops.env, "execute", return_value={"output": operations.NOT_REGULAR_SENTINEL}), \
            patch.object(ops, "_read_file_native", side_effect=AssertionError("native reader")):
        result = ops.read_file(path)
    assert result.error and "regular file" in result.error


def test_write_and_v4a_still_use_git_bash(ops, tmp_path):
    path = tmp_path / "edit.txt"
    path.write_bytes(b"before\n")
    with patch.object(ops.env, "execute", wraps=ops.env.execute) as execute, \
            patch.object(operations._native_io, "atomic_write", side_effect=AssertionError("native write")), \
            patch.object(operations._native_io, "write_refusal", side_effect=AssertionError("native preflight")):
        written = ops.write_file(str(path), "middle\n")
        assert written.error is None, written
        assert path.read_bytes() == b"middle\n"
        execute.assert_called()
        execute.reset_mock()
        payload = f"*** Begin Patch\n*** Update File: {path}\n@@\n-middle\n+after\n*** End Patch"
        changed = ops.patch_v4a(payload)
        assert changed.error is None, changed
        assert path.read_bytes() == b"after\n"
        execute.assert_called()



def test_missing_or_denied_read_returns_no_content(ops, tmp_path):
    path = tmp_path / "not-present.txt"
    result = ops.read_file(str(path))
    assert result.error and "not found" in result.error.lower()
    assert not result.content
    path.write_bytes(b"not returned\n")
    with patch.object(windows_read, "open_page", side_effect=PermissionError(13, "Permission denied")):
        denied = _native_page(ops, str(path))
    assert denied.error and "Permission denied" in denied.error and not denied.content and denied._snapshot is None


def test_unicode_crossing_sample_and_chunk_boundary(ops, tmp_path):
    path = tmp_path / "utf8.txt"
    # Four-byte UTF-8 characters straddle the sniff sample and 1 MiB scan chunk.
    raw = b"x" * 998 + "😀".encode() + b"\n"
    raw += b"x" * ((1 << 20) - len(raw) - 2) + "😀".encode() + b"\r\n"
    raw += "граница\n".encode()
    path.write_bytes(raw)
    result = _native_page(ops, str(path), offset=3, limit=1)
    assert not result.error and result.content == "3|граница" and result.total_lines == 3
    assert result.file_size == len(raw)


def test_binary_is_not_inlined_as_text(ops, tmp_path):
    path = tmp_path / "unnamed-format.txt"
    path.write_bytes(b"\x00\x01\x02" * 30)
    result = ops.read_file(str(path))
    assert result.is_binary and not result.content


def test_native_tool_read_preserves_repeat_guard(ops, tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setattr(tool, "_get_file_ops", lambda *_: ops)
    path = tmp_path / "dedup.txt"
    path.write_bytes(b"first\n")
    version = tracking._file_version(str(path))
    with patch.object(ops.env, "execute", wraps=ops.env.execute) as execute:
        first, second, third = [json.loads(tool.read_file_tool(str(path), task_id="windows-repeat"))
                                for _ in range(3)]
    execute.assert_not_called()
    assert first["content"] == "1|first"
    if version is not None:
        assert second["status"] == "unchanged"
        assert third["guardrail_refusal"]
    else:
        # The existing Windows tracker can refuse to equate a handle's ctime
        # to a path's ctime. Fall open to fresh content, never a false stub.
        assert second["content"] == third["content"] == "1|first"



def test_uncertain_windows_file_identity_keeps_shell(ops, tmp_path):
    path = tmp_path / "identity.txt"
    path.write_bytes(b"first\n")
    unknown = SimpleNamespace(st_ino=0, st_mode=path.stat().st_mode, st_size=6)
    with patch.object(windows_read, "_local_regular_stat", return_value=unknown), \
            patch.object(ops.env, "execute", return_value={"output": operations.NOT_REGULAR_SENTINEL}) as execute:
        result = ops.read_file(str(path))
    execute.assert_called_once()
    assert result.error and "regular file" in result.error


@pytest.mark.parametrize("replace", [False, True])
def test_windows_native_read_does_not_lock_out_delete_or_replace(ops, tmp_path, monkeypatch, replace):
    path, other = tmp_path / "live.txt", tmp_path / "replacement.txt"
    path.write_bytes(b"previous\n")
    other.write_bytes(b"replacement\n")
    chunks = models.page_chunks
    reached = False

    def mutate_while_open(*args):
        nonlocal reached
        reached = True
        if replace:
            # Win32 MoveFileEx replacement-in-place still has platform limits.
            # Rename the open object aside, publish the new name and unlink it.
            moved = path.with_suffix(".old")
            path.rename(moved)
            os.replace(other, path)
            moved.unlink()
        else:
            path.unlink()
        yield from chunks(*args)

    monkeypatch.setattr(models, "page_chunks", mutate_while_open)
    result = _native_page(ops, str(path))
    assert reached and (path.read_bytes() == b"replacement\n" if replace else not path.exists())
    assert result.error and "File changed" in result.error
    assert not result.content and result._snapshot is None



def test_junction_ancestor_leaves_the_read_on_shell(ops, tmp_path):
    target, junction = tmp_path / "target", tmp_path / "junction"
    target.mkdir()
    (target / "page.txt").write_bytes(b"first\n")
    created = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(junction), str(target)],
                             capture_output=True, check=False)
    if created.returncode:
        pytest.skip("the test volume cannot create a directory junction")
    try:
        with patch.object(ops.env, "execute", return_value={"output": operations.NOT_REGULAR_SENTINEL}) as execute:
            ops.read_file(str(junction / "page.txt"))
        execute.assert_called_once()
    finally:
        junction.rmdir()


@pytest.mark.parametrize("body,expected", [(b"a\r\n", b"a\n"), (b"a\rb\n", b"a\r\n")])
@pytest.mark.parametrize("split", [False, True])
def test_cr_before_exact_byte_clamp(monkeypatch, body, expected, split):
    if split:
        monkeypatch.setattr(models, "page_chunks", lambda *_: iter(((False, body[:2]), (False, body[2:]))))
    page = models.scan_page(BytesIO(body), len(body), None, b"", 1, 1, 2, normalize_crlf=True)
    assert (page.data, page.newline_count) == (expected, 1)



def test_long_windows_path_does_not_probe_file(ops):
    long_path = "C:/" + "dir/" * 70 + "page.txt"
    with patch.object(windows_read, "_local_regular_stat", side_effect=AssertionError("native probe")), \
            patch.object(ops.env, "execute", return_value={"output": operations.NOT_REGULAR_SENTINEL}) as execute:
        ops.read_file(long_path)
    execute.assert_called_once()


def test_confined_backend_does_not_read_an_existing_host_file(tmp_path):
    class Confined(LocalEnvironment):
        uses_host_filesystem = False

    path = tmp_path / "host.txt"
    path.write_bytes(b"not a backend file\n")
    env = Confined(cwd=str(tmp_path), persistent=False)
    try:
        with patch.object(env, "execute", return_value={"output": operations.NOT_REGULAR_SENTINEL}) as execute:
            result = operations.ShellFileOperations(env).read_file(str(path))
        execute.assert_called_once()
        assert result.error and not result.content
    finally:
        env.cleanup()
