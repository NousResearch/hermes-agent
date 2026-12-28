"""Bulk upload to a Windows (MSYS/Git Bash) SSH remote extracts with the built-in Windows tar.

The remote OS comes from the connect-time home probe (one round trip); Linux and macOS remotes keep
the original extract command byte for byte.
"""

from types import SimpleNamespace

import pytest

from terminal_backends import ssh as ssh_env
from terminal_backends.ssh import SSHEnvironment

HOME = "/c/Users/tester"
BASE = f"{HOME}/.hermes"
POSIX_EXTRACT = f"tar xf - --no-overwrite-dir -C {BASE}"
PROBE = "echo $HOME; uname -s 2>/dev/null || :"


@pytest.fixture
def connect(monkeypatch):
    """Build an SSHEnvironment whose connect-time probe answers with ``stdout``; returns (env, calls)."""
    monkeypatch.setattr(ssh_env.shutil, "which", lambda _name: "/usr/bin/ssh")
    monkeypatch.setattr(ssh_env.SSHEnvironment, "_establish_connection", lambda self: None)
    monkeypatch.setattr(ssh_env.SSHEnvironment, "init_session", lambda self: None)
    built = []

    def build(stdout="", returncode=0, exc=None):
        calls = []

        def fake_run_ssh(self, cmd, timeout=None, **_):
            calls.append(cmd)
            if exc is not None:
                raise exc
            return SimpleNamespace(returncode=returncode, stdout=stdout, stderr="")

        monkeypatch.setattr(ssh_env.SSHEnvironment, "_run_ssh", fake_run_ssh)
        env = SSHEnvironment(host="example.com", user="tester", sync_files=False)
        built.append(env)
        return env, calls

    yield build
    for env in built:
        if getattr(env, "_socket_ref_held", False):
            env._socket_ref_held = False
            ssh_env._release_control_socket_ref(env.control_socket)


@pytest.mark.parametrize("uname", ["MINGW64_NT-10.0-19045", "MSYS_NT-10.0", "CYGWIN_NT-10.0"])
def test_msys_remote_uses_windows_tar_with_msys_fallback(connect, uname):
    env, calls = connect(f"{HOME}\n{uname}\n")
    assert env._remote_home == HOME and env._remote_home_detected
    cmd = env._remote_extract_command(BASE)
    assert cmd.startswith('t="$(cygpath -u "$SYSTEMROOT")/System32/tar.exe"; if [ -x "$t" ]; then ')
    assert f'"$t" -xf - -C "$(cygpath -w {BASE})"' in cmd
    assert cmd.endswith(f"else {POSIX_EXTRACT}; fi")  # hosts without tar.exe keep the old path
    assert calls == [PROBE]  # home and OS in one round trip; nothing extra at upload


@pytest.mark.parametrize("uname", ["Linux", "Darwin", "FreeBSD"])
def test_posix_remote_keeps_the_original_extract(connect, uname):
    env, calls = connect(f"/home/tester\n{uname}\n")
    assert env._remote_home == "/home/tester"
    assert env._remote_extract_command("/home/tester/.hermes") == \
        "tar xf - --no-overwrite-dir -C /home/tester/.hermes"
    assert calls == [PROBE]


def test_remote_without_uname_output_is_not_msys(connect):
    env, _ = connect(f"{HOME}\n")
    assert env._remote_home == HOME
    assert env._remote_extract_command(BASE) == POSIX_EXTRACT


@pytest.mark.parametrize("kwargs", [{"exc": RuntimeError("connection lost")}, {"returncode": 255}])
def test_probe_failure_guesses_home_and_keeps_the_original_extract(connect, kwargs):
    env, calls = connect(f"{HOME}\nMINGW64_NT-10.0\n", **kwargs)
    assert env._remote_home == "/home/tester" and not env._remote_home_detected
    assert env._remote_extract_command("/home/tester/.hermes") == \
        "tar xf - --no-overwrite-dir -C /home/tester/.hermes"
    assert calls == [PROBE]


def test_empty_home_line_falls_back_even_when_uname_answers(connect):
    env, _ = connect("\nLinux\n")
    assert env._remote_home == "/home/tester" and not env._remote_home_detected


def test_base_with_spaces_is_quoted_in_both_branches(connect):
    env, _ = connect("/c/Users/Some One\nMINGW64_NT-10.0\n")
    cmd = env._remote_extract_command("/c/Users/Some One/.hermes")
    assert "-C \"$(cygpath -w '/c/Users/Some One/.hermes')\"" in cmd
    assert "--no-overwrite-dir -C '/c/Users/Some One/.hermes'; fi" in cmd


@pytest.mark.parametrize("uname, shared", [("MINGW64_NT-10.0-19045", False), ("Linux", True)])
def test_only_an_msys_upload_leaves_the_shared_connection(connect, monkeypatch, tmp_path, uname, shared):
    """A session on a shared connection can lose its end of input there, and the extract then never exits."""
    env, _ = connect(f"{HOME}\n{uname}\n")
    monkeypatch.setattr(ssh_env, "_SSH_MULTIPLEX", True)
    spawned = []

    class _Done:
        returncode, stdout, stderr = 0, SimpleNamespace(close=lambda: None), None

        def __init__(self, cmd, **_kwargs):
            spawned.append(cmd)

        def communicate(self, timeout=None):
            return b"", b""

        def poll(self):
            return None

    monkeypatch.setattr(ssh_env.subprocess, "Popen", _Done)
    (tmp_path / "skill.md").write_text("x", encoding="utf-8")
    env._ssh_bulk_upload([(str(tmp_path / "skill.md"), f"{BASE}/skill.md")])
    upload = next(cmd for cmd in spawned if cmd[0] == "ssh")
    assert ("ControlMaster=auto" in upload) is shared and ("ControlPath=none" in upload) is not shared
