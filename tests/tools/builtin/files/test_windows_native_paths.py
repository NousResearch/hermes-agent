"""Windows native-path resolution for the in-process file tools.

``_windows_native_path`` is a pure translation (same result on every host); the ``Shell`` gate and
the Git-Bash-path behavior contracts need a real Windows host, where ``sys.platform`` selects them.
"""

from pathlib import Path

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files import operations as file_operations
from tools.builtin.files.operations import Shell, ShellFileOperations


class _HostEnv:
    uses_host_filesystem = True

    def __init__(self, cwd: str):
        self.cwd = cwd


def _git_bash_path(path: Path) -> str:
    posix = path.as_posix()  # C:/Users/...
    return f"/{posix[0].lower()}{posix[2:]}"


@pytest.mark.parametrize(
    "cwd, path, expected",
    [
        # MSYS drive paths (/c/..., /cygdrive/c/..., /mnt/c/...) become native drive paths.
        ("C:\\Users\\me", "/c/Users/x", "C:\\Users\\x"),
        ("C:\\Users\\me", "/c/Users/x/file.txt", "C:\\Users\\x\\file.txt"),
        ("C:\\Users\\me", "/cygdrive/d/repo", "D:\\repo"),
        ("C:\\Users\\me", "/mnt/e/data/file.txt", "E:\\data\\file.txt"),
        # Rooted MSYS paths belong to the Git installation: only the shell can resolve them.
        ("C:\\Users\\me", "/usr/local/bin/tool", None),
        ("C:\\Users\\me", "/tmp/file.txt", None),
        ("C:\\Users\\me", "/dev/null", None),
        # Drive paths (backslash or forward slash) pass through; drive-relative has no anchor.
        ("C:\\Users\\me", "C:\\Users\\x", "C:\\Users\\x"),
        ("C:\\Users\\me", "C:/Users/x", "C:/Users/x"),
        ("C:\\Users\\me", "c:relative.txt", None),
        # UNC paths pass through in both spellings.
        ("C:\\Users\\me", "\\\\server\\share\\dir\\file.txt", "\\\\server\\share\\dir\\file.txt"),
        ("C:\\Users\\me", "//server/share/dir/file.txt", "//server/share/dir/file.txt"),
        # Relative paths join cwd, translating an MSYS cwd and refusing an untranslatable one.
        ("C:\\Users\\me", "notes.txt", "C:\\Users\\me\\notes.txt"),
        ("C:\\Users\\me", "sub/file.txt", "C:\\Users\\me\\sub/file.txt"),
        ("/c/Users/me", "notes.txt", "C:\\Users\\me\\notes.txt"),
        ("/usr/home", "notes.txt", None),
        ("//server/share", "notes.txt", "//server/share\\notes.txt"),
        # Missing inputs have no native spelling.
        ("C:\\Users\\me", "", None),
        ("C:\\Users\\me", None, None),
        ("", "notes.txt", None),
        (None, "notes.txt", None),
    ],
    ids=lambda value: repr(value),
)
def test_windows_native_path_translates_git_bash_paths(cwd, path, expected):
    assert file_operations._windows_native_path(cwd, path) == expected


def test_file_fast_path_requires_host_filesystem(monkeypatch):
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ", raising=False)
    shell = Shell(_HostEnv("C:\\Users\\me"))
    shell.env.uses_host_filesystem = False
    assert shell.file_fast_path_enabled() is False


@pytest.mark.platforms("windows")
def test_windows_shell_selects_native_paths_and_respects_the_kill_switch(monkeypatch):
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ", raising=False)
    shell = Shell(_HostEnv("C:\\Users\\me"))
    assert shell.file_fast_path_enabled() is True
    assert shell.native_path("/c/Users/me/notes.txt") == "C:\\Users\\me\\notes.txt"
    assert shell.native_path("notes.txt") == "C:\\Users\\me\\notes.txt"
    assert shell.native_path("/usr/local/bin/tool") is None

    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
    assert shell.file_fast_path_enabled() is False


def _spy_on_execute(monkeypatch, ops):
    calls = []
    env = ops.env
    real_execute = type(env).execute.__get__(env, type(env))

    def spy(command, *args, **kwargs):
        calls.append(command)
        return real_execute(command, *args, **kwargs)

    monkeypatch.setattr(env, "execute", spy)
    return calls


@pytest.mark.platforms("windows")
def test_read_file_uses_the_native_path_for_a_git_bash_style_path(tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ", raising=False)
    target = tmp_path / "notes.txt"
    target.write_bytes(b"alpha\nbeta\n")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path), persistent=False))
    calls = _spy_on_execute(monkeypatch, ops)
    try:
        result = ops.read_file(_git_bash_path(target))
    finally:
        ops.env.cleanup()
    assert result.error is None
    assert result.content == "1|alpha\n2|beta"
    assert calls == []


@pytest.mark.platforms("windows")
def test_write_file_replaces_an_existing_git_bash_style_path_without_shell_verification(
        tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ", raising=False)
    target = tmp_path / "notes.txt"
    target.write_bytes(b"old\n")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path), persistent=False))
    calls = _spy_on_execute(monkeypatch, ops)
    try:
        result = ops.write_file(_git_bash_path(target), "new\n")
    finally:
        ops.env.cleanup()
    assert result.error is None and result.verified is True
    assert target.read_bytes() == b"new\n"
    # The shell path verifies with `sha256sum`; the native path reads and hashes in-process.
    assert not any("sha256sum" in call for call in calls), calls


@pytest.mark.platforms("windows")
def test_patch_replace_edits_a_git_bash_style_path_without_shell_reads(tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ", raising=False)
    target = tmp_path / "notes.txt"
    target.write_bytes(b"alpha\nbeta\n")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path), persistent=False))
    calls = _spy_on_execute(monkeypatch, ops)
    try:
        result = ops.patch_replace(_git_bash_path(target), "beta", "gamma")
    finally:
        ops.env.cleanup()
    assert result.error is None, result.error
    assert target.read_bytes() == b"alpha\ngamma\n"
    # The shell read/verify path transports bytes with `base64` / `sha256sum`.
    assert not any("base64" in call or "sha256sum" in call for call in calls), calls
