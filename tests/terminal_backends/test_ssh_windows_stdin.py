"""Command input for a Windows (MSYS/Git Bash) SSH remote arrives whole or the command does not run.

An MSYS reader loses bytes of a Win32-OpenSSH stdin pipe, so the content travels as a one-entry tar that the
native Windows tar unpacks first. The fake ``ssh`` runs the remote command string through the local bash, as sshd
does, and a fake ``System32/tar.exe`` answers like the Windows one: a stream of zero bytes is a valid empty archive.
"""

import io
import stat
import sys
import tarfile
import types

import pytest

from terminal_backends import ssh as ssh_env
from terminal_backends.environment import BaseEnvironment
from tools.builtin.files.operations import ShellFileOperations

posix_shell = pytest.mark.platforms("posix")

_FAKE_SSH = """#!{python} -S
import os, sys
args = sys.argv[1:]
while args and args[0].startswith("-"):
    if args[0] == "--":
        args = args[1:]
        break
    args = args[2:]  # every other option ssh gets here takes a value
cut = os.path.join(os.path.dirname(sys.argv[0]), "cut-after")
if os.path.exists(cut):  # a connection that delivers only the first bytes of stdin
    data = sys.stdin.buffer.read()[:int(open(cut).read())]
    r, w = os.pipe()
    if os.fork() == 0:
        os.close(r)
        os.write(w, data)
        os._exit(0)
    os.close(w)
    os.dup2(r, 0)
os.execvp("bash", ["bash", "-c", " ".join(args[1:])])
"""

_FAKE_WINDOWS_TAR = """#!{python} -S
import subprocess, sys
data = sys.stdin.buffer.read()
if not data:  # bsdtar: nothing to extract is success, unless an entry was asked for by name
    named = sys.argv[3:]
    sys.exit(f"tar.exe: {{named[0]}}: Not found in archive" if named else 0)
sys.exit(1 if subprocess.run(["tar", *sys.argv[1:]], input=data).returncode else 0)
"""


def _executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _bare_env(tmp_path, *, msys):
    env = ssh_env.SSHEnvironment.__new__(ssh_env.SSHEnvironment)
    env.get_temp_dir = lambda: str(tmp_path / "remote-tmp")
    BaseEnvironment.__init__(env, cwd=str(tmp_path), timeout=60)
    env.host, env.user, env.port, env.key_path = "remote.example", "alice", 22, ""
    env.control_socket = tmp_path / "control.sock"
    env._sync_manager = None
    env._pending_remote_kills = []
    env._snapshot_ready = True  # sourcing a missing snapshot is a no-op; avoids a login shell
    env._remote_msys = msys
    return env


@pytest.fixture()
def host(tmp_path, monkeypatch):
    """An MSYS-flagged remote over the fake ssh; ``.cut(n)`` makes the link drop everything past n bytes."""
    bin_dir = tmp_path / "bin"
    windows_tar = tmp_path / "windows" / "System32" / "tar.exe"
    (tmp_path / "remote-tmp").mkdir()
    _executable(bin_dir / "ssh", _FAKE_SSH.format(python=sys.executable))
    _executable(bin_dir / "cygpath", '#!/bin/sh\nprintf "%s\\n" "$2"\n')
    _executable(windows_tar, _FAKE_WINDOWS_TAR.format(python=sys.executable))
    monkeypatch.setenv("SYSTEMROOT", str(tmp_path / "windows"))
    monkeypatch.setenv("PATH", str(bin_dir), prepend=":")
    env = _bare_env(tmp_path, msys=True)
    return types.SimpleNamespace(
        env=env, files=ShellFileOperations(env, cwd=str(tmp_path)), bin=bin_dir, windows_tar=windows_tar,
        cut=lambda n: (bin_dir / "cut-after").write_text(str(n), encoding="utf-8"),
        staged=lambda: [p.name for p in (tmp_path / "remote-tmp").glob(".hermes-*")])


@pytest.mark.parametrize("data", ["", "x", "a\r\nb\n\x00\x1a\udcff\u00e9", "line\n" * 50_000],
                         ids=["empty", "one-byte", "binary", "large"])
def test_the_archive_carries_the_exact_bytes(data):
    archive, size = ssh_env._stdin_as_tar(data)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        (entry,) = tar.getmembers()
        assert entry.name == "stdin" and entry.size == size
        assert tar.extractfile(entry).read() == data.encode("utf-8", "surrogateescape")


@pytest.mark.parametrize("msys, data", [(False, "content"), (True, None)], ids=["posix-remote", "no-input"])
def test_other_commands_are_sent_unchanged(tmp_path, monkeypatch, msys, data):
    sent = []
    monkeypatch.setattr(ssh_env, "_popen_bash",
                        lambda cmd, stdin=None, **_kw: sent.append((cmd[-1], stdin)) or types.SimpleNamespace())
    _bare_env(tmp_path, msys=msys)._run_bash("cat > /x", stdin_data=data)
    ((script, stdin),) = sent
    assert stdin == data and "tar" not in script and "hermes-stdin" not in script


@pytest.mark.parametrize("data", ["content", ""])
def test_an_msys_remote_receives_through_the_native_tar_on_its_own_connection(tmp_path, monkeypatch, data):
    sent = []
    monkeypatch.setattr(ssh_env, "_popen_bash",
                        lambda cmd, stdin=None, **_kw: sent.append((cmd, stdin)) or types.SimpleNamespace())
    env = _bare_env(tmp_path, msys=True)
    monkeypatch.setattr(ssh_env, "_SSH_MULTIPLEX", True)
    env._run_bash("cat > /x", stdin_data=data)
    env._run_bash("ls")
    (with_input, stdin), (without_input, _) = sent
    assert stdin == ssh_env._stdin_as_tar(data)[0]
    assert "System32/tar.exe" in with_input[-1] and with_input[-1].index("tar.exe") < with_input[-1].index("cat > /x")
    assert "ControlPath=none" in with_input and "ControlMaster=auto" not in with_input
    assert "ControlMaster=auto" in without_input


@posix_shell
@pytest.mark.parametrize("content", ["one\n", "no newline", "a\r\nb\r\n\ttab $HOME `x` 'q'\n", "0123456789abcdef\n" * 60_000],
                         ids=["short", "unterminated", "crlf-and-quotes", "one-megabyte"])
def test_write_file_is_exact_and_leaves_nothing_behind(host, tmp_path, content):
    result = host.files.write_file(str(tmp_path / "out.txt"), content)
    assert result.error is None and (tmp_path / "out.txt").read_bytes() == content.encode()
    assert host.staged() == []


@posix_shell
@pytest.mark.parametrize("delivered", [0, 300, 30_000])
def test_input_cut_short_never_starts_the_command(host, tmp_path, delivered):
    target = tmp_path / "keep.txt"
    target.write_bytes(b"old content\n")
    host.cut(delivered)
    result = host.env.execute(f"cat > {target}; touch {tmp_path / 'ran'}", stdin_data="new line\n" * 10_000)
    assert result["returncode"] != 0 and "did not arrive complete" in result["output"]
    assert target.read_bytes() == b"old content\n" and not (tmp_path / "ran").exists()
    assert host.staged() == []


@posix_shell
def test_an_intentionally_empty_input_runs_the_command_but_a_lost_one_does_not(host, tmp_path):
    ran = tmp_path / "ran"
    assert host.env.execute(f"cat > {ran}", stdin_data="")["returncode"] == 0
    assert ran.read_bytes() == b""
    ran.unlink()
    host.cut(0)
    assert host.env.execute(f"cat > {ran}", stdin_data="")["returncode"] != 0 and not ran.exists()


@posix_shell
def test_input_without_a_byte_form_never_starts_the_command(host, tmp_path):
    result = host.env.execute(f"touch {tmp_path / 'ran'}", stdin_data="\ud800")
    assert result["returncode"] != 0 and "surrogates not allowed" in result["stdin_error"]
    assert not (tmp_path / "ran").exists() and host.staged() == []


@posix_shell
def test_a_host_without_the_native_tar_is_refused(host, tmp_path):
    host.windows_tar.unlink()
    result = host.env.execute(f"touch {tmp_path / 'ran'}", stdin_data="content")
    assert result["returncode"] != 0 and "no System32/tar.exe" in result["output"]
    assert not (tmp_path / "ran").exists()


@posix_shell
def test_staged_input_that_cannot_be_removed_stops_the_command_and_is_retried(host, tmp_path):
    once = tmp_path / "failed-once"
    _executable(host.bin / "rm", f'#!/bin/sh\n[ -e {once} ] && exec /bin/rm "$@"\n: > {once}\nexit 1\n')
    result = host.env.execute(f"touch {tmp_path / 'ran'}", stdin_data="content")
    assert once.exists() and not (tmp_path / "ran").exists()
    assert result["returncode"] != 0 and "could not be removed" in result["output"]
    assert host.staged() == []


@posix_shell
def test_a_command_keeps_its_own_exit_status_and_unread_input_is_harmless(host):
    result = host.env.execute("head -c 3; exit 7", stdin_data="abcdef\n" * 50_000)
    assert result["returncode"] == 7 and result["output"].startswith("abc")
