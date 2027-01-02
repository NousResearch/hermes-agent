"""Vision given the gateway-host path of a staged file reads it at the sandbox's path for it.

An ``@file:`` reference carries the host path of an upload under ``<HERMES_HOME>/attachments``.
That directory is mounted (or synced) into the sandbox, but the host spelling does not exist there.
"""
import asyncio
import base64
import subprocess
from types import SimpleNamespace

import pytest

from hermes_scope import Principal, Scope
from terminal_backends import conformance, lifecycle, ssh
from terminal_backends.terminal_scope import bind_terminal_task
from tools import terminal_tool
from tools.image_source import ResolveContext, SourceNotFound, _permitted_host_read_target, resolve_image_source

PNG = base64.b64decode(
    b"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=")


class _Sandbox:
    """A sandbox holding only *files* (shell word -> bytes)."""

    def __init__(self, files=None, **attrs):
        self.files, self.commands = files or {}, []
        self.__dict__.update(attrs)

    def execute(self, cmd, **_kw):
        self.commands.append(cmd)
        for word, data in self.files.items():
            if f"< {word} |" in cmd:
                return {"returncode": 0, "output": base64.b64encode(data).decode()}
        return {"returncode": 1, "output": "No such file or directory"}


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    (home / "attachments").mkdir(parents=True)
    (home / "attachments" / "photo.png").write_bytes(PNG)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "true")
    monkeypatch.setattr(terminal_tool, "ensure_task_env", lambda *_a, **_k: None)
    return home


def _resolve(monkeypatch, env, src):
    with bind_terminal_task("t1"):
        key = terminal_tool._resolve_container_task_id("t1")
        monkeypatch.setattr(terminal_tool, "_active_environments", {key: env})
        return asyncio.run(resolve_image_source(str(src), ResolveContext(task_id="t1")))


def _remote_shell(remote):
    """``execute`` running the real command in ``bash``, with *remote* as the login home."""
    def execute(cmd, **_kw):
        done = subprocess.run(["bash", "-c", cmd], cwd=remote, env={"HOME": str(remote), "PATH": "/usr/bin:/bin"},
                              capture_output=True, text=True, check=False)
        return {"returncode": done.returncode, "output": done.stdout + done.stderr}
    return execute


def _mounts(home):
    return {str(home / "attachments"): "/root/.hermes/attachments"}


@pytest.mark.parametrize("prefix", ["", "file://"])
def test_mounted_attachment_host_path_is_read_in_the_container(home, monkeypatch, prefix):
    photo = home / "attachments" / "photo.png"
    env = _Sandbox({"/root/.hermes/attachments/photo.png": PNG}, cache_mounts=_mounts(home))
    assert _permitted_host_read_target(photo, ResolveContext(task_id="t1")) is None
    result = _resolve(monkeypatch, env, f"{prefix}{photo}")
    assert (result.origin, result.data) == ("container", PNG)


@pytest.mark.parametrize("persistent,mounts", [("false", {}), ("true", {})])
def test_unmounted_attachment_fails_closed(home, monkeypatch, persistent, mounts):
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", persistent)
    env = _Sandbox({"/root/.hermes/attachments/photo.png": b"another session's"}, cache_mounts=mounts)
    with pytest.raises(SourceNotFound):
        _resolve(monkeypatch, env, home / "attachments" / "photo.png")
    assert env.commands and not any("/root/.hermes" in c for c in env.commands)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("folder", ["attachments", "cache/images"])
def test_hosted_scope_never_maps_the_profile_cache(home, monkeypatch, folder):
    env = _Sandbox({f"/root/.hermes/{folder}/photo.png": PNG}, cache_mounts=_mounts(home))
    monkeypatch.setattr("tools.image_source._get_active_env", lambda _task: env)
    photo = home / folder / "photo.png"
    photo.parent.mkdir(parents=True, exist_ok=True)
    photo.write_bytes(PNG)
    scope = Scope("acme", "agent-a", Principal("u1"), owner=Principal("u1"), can_administer=True)
    with conformance._bind(scope), pytest.raises(SourceNotFound):
        asyncio.run(resolve_image_source(str(photo), ResolveContext(task_id="t1")))
    assert env.commands and all(f"< {photo} |" in c for c in env.commands)


@pytest.mark.platforms("posix")
def test_other_paths_keep_their_meaning(home, tmp_path, monkeypatch):
    work = tmp_path / "work"
    monkeypatch.chdir(home)  # a relative name is the sandbox's, even when this process has a match
    env = _Sandbox(cache_mounts=_mounts(home), host_cwd=str(work), host_cwd_mount="/workspace")
    outside = tmp_path / "secret.png"
    outside.write_bytes(PNG)
    for src, expected in [("/root/.hermes/attachments/photo.png", "/root/.hermes/attachments/photo.png"),
                          (work / "a.png", "/workspace/a.png"),
                          ("attachments/photo.png", "attachments/photo.png"),
                          ("/etc/passwd", "/etc/passwd"), (outside, str(outside))]:
        env.commands.clear()
        with pytest.raises(SourceNotFound):
            _resolve(monkeypatch, env, src)
        assert env.commands and all(f"< {expected} |" in c for c in env.commands), src


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("name", ["synced.png", "my photo.png", "$(touch pwned) `touch pwned`; it's \"x\".png"])
def test_synced_attachment_opens_under_the_remote_home(home, tmp_path, monkeypatch, name):
    """ssh-style backends sync to ``~/.hermes``: run the real command with a different ``HOME``.

    The file exists only there, because this stand-in shell can see the gateway's files too."""
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    remote = tmp_path / "remote home"
    (remote / ".hermes" / "attachments").mkdir(parents=True)
    (remote / ".hermes" / "attachments" / name).write_bytes(PNG)

    env = SimpleNamespace(execute=_remote_shell(remote), _sync_manager=object())
    result = _resolve(monkeypatch, env, home / "attachments" / name)
    assert (result.origin, result.data) == ("container", PNG)
    assert not (remote / "pwned").exists()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("namesake", [False, True])
@pytest.mark.parametrize("disabled_by", ["config", "task override"])
def test_unsynced_ssh_reads_the_shared_path_as_given(home, tmp_path, monkeypatch, disabled_by, namesake):
    """``ssh_sync_files: false`` over a shared filesystem: nothing was copied to the remote home, so a
    file of the same name there is a different file."""
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setenv("TERMINAL_SSH_HOST", "stand-in.invalid")
    monkeypatch.setenv("TERMINAL_SSH_USER", "example")
    monkeypatch.setenv("TERMINAL_SSH_SYNC_FILES", "false" if disabled_by == "config" else "true")
    monkeypatch.setattr(terminal_tool, "_task_env_overrides", {})
    if disabled_by == "task override":
        terminal_tool.register_task_env_overrides("t1", {"env_type": "ssh", "ssh_sync_files": False})
    remote = tmp_path / "remote home"
    (remote / ".hermes" / "attachments").mkdir(parents=True)
    if namesake:
        (remote / ".hermes" / "attachments" / "photo.png").write_bytes(PNG + b"unrelated")

    monkeypatch.setattr(ssh, "_open_control_dir", lambda: (tmp_path, False))
    monkeypatch.setattr(ssh, "_ensure_ssh_available", lambda: None)
    monkeypatch.setattr(ssh.SSHEnvironment, "_establish_connection", lambda _self: None)
    monkeypatch.setattr(ssh.SSHEnvironment, "_detect_remote_home", lambda _self: str(remote))
    monkeypatch.setattr(ssh.SSHEnvironment, "init_session", lambda _self: None)
    env = lifecycle._create_configured_env(
        terminal_tool._get_env_config(), "ssh", image="", cwd="~", timeout=30, task_id="t1", host_cwd=None,
        overrides=terminal_tool.resolve_task_overrides("t1"))
    monkeypatch.setattr(env, "execute", _remote_shell(remote))
    try:
        result = _resolve(monkeypatch, env, home / "attachments" / "photo.png")
    finally:
        env.cleanup()
    assert (result.origin, result.data) == ("container", PNG)
