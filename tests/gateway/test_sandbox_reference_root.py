"""Which host folder a chat message's ``@`` references read when the terminal runs in a sandbox.

Regression for #169914: with a non-local backend and no ``terminal.cwd`` the root fell back to the
gateway user's home, whose files the sandboxed agent cannot see with its own tools.
"""
import subprocess
from pathlib import Path

import pytest

from agent.runtime_scope import bind_state, scope_for_profile
from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.run_bootstrap import _start_gateway_resolve_terminal_cwd
from gateway.session import SessionSource

CHAT = SessionSource(platform=Platform.TELEGRAM, chat_id="123", user_id="123")


@pytest.fixture
def host(tmp_path, monkeypatch):
    """The account home: a git checkout with one changed file, which is also the daemon's own cwd."""
    home = tmp_path / "account"
    (home / ".hermes").mkdir(parents=True)
    (home / "notes.txt").write_text("HOME-FILE\n")

    def git(*args):
        subprocess.run(["git", "-C", str(home), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                       check=True, capture_output=True)
    git("init", "-q")
    git("add", "notes.txt")
    git("commit", "-qm", "x")
    (home / "notes.txt").write_text("HOME-FILE changed\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(Path, "home", lambda: home)
    # Docker's mount refusal also reads the OS account's Hermes root, from the password database.
    monkeypatch.setattr("hermes_constants._account_home", lambda: home)
    monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    monkeypatch.delenv("MESSAGING_CWD", raising=False)
    monkeypatch.chdir(home)
    return home


async def _expand(message):
    async def context_length(_source, _session_key):
        return 200_000
    runner = object.__new__(GatewayRunner)
    runner._inbound_model_context_length = context_length
    expanded = await runner._expand_inbound_context_references(CHAT, "key", message)
    assert expanded is not None
    return expanded


REFERENCES = ["@file:~/notes.txt", "@file:notes.txt", "@folder:.", "@folder:~", "@diff", "@git:1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["docker", "ssh"])
async def test_a_sandboxed_gateway_without_a_cwd_attaches_nothing_from_the_host_home(host, monkeypatch, backend):
    monkeypatch.setenv("TERMINAL_ENV", backend)
    _start_gateway_resolve_terminal_cwd()
    for reference in REFERENCES:
        text = await _expand(reference)
        assert "Attached Context" not in text and "Context Warnings" in text, reference


@pytest.mark.asyncio
@pytest.mark.parametrize("cwd_config, dotenv", [
    ("", ""), ("  cwd: .\n", ""), ("  cwd: ''\n", ""), ("", "TERMINAL_CWD=.\n"),
], ids=["unset", "placeholder", "empty", "env-placeholder"])
async def test_a_sandboxed_served_profile_without_a_cwd_attaches_nothing_from_the_host(host, cwd_config, dotenv):
    profile = host / ".hermes" / "profiles" / "work"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text(f"terminal:\n  backend: docker\n{cwd_config}")
    (profile / ".env").write_text(dotenv)
    with bind_state(scope_for_profile(profile), secrets={}):
        for reference in REFERENCES:
            text = await _expand(reference)
            assert "Attached Context" not in text and "Context Warnings" in text, reference


@pytest.mark.asyncio
async def test_a_sandboxed_gateway_still_attaches_staged_files_and_its_configured_folder(host, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    staged = host / ".hermes" / "attachments" / "upload.txt"
    staged.parent.mkdir()
    staged.write_text("UPLOADED")
    assert "UPLOADED" in await _expand(f"@file:{staged}")
    project = host / "project"
    project.mkdir()
    (project / "readme.txt").write_text("PROJECT-FILE")
    monkeypatch.setenv("TERMINAL_CWD", str(project))
    assert "PROJECT-FILE" in await _expand("@file:readme.txt")


@pytest.mark.asyncio
@pytest.mark.parametrize("backend, cwd", [(None, None), ("", None), ("local", None), (" Local ", None), ("local", "")])
async def test_the_local_backend_keeps_its_root(host, monkeypatch, backend, cwd):
    if backend is None:
        monkeypatch.delenv("TERMINAL_ENV", raising=False)
    else:
        monkeypatch.setenv("TERMINAL_ENV", backend)
    if cwd is not None:
        monkeypatch.setenv("TERMINAL_CWD", cwd)
    assert "HOME-FILE" in await _expand("@file:notes.txt")


@pytest.mark.asyncio
@pytest.mark.parametrize("cwd", ["~", "~/project"])
async def test_an_ssh_home_folder_is_the_remote_users_home(host, monkeypatch, cwd):
    """``~`` stays unexpanded for ssh because the remote shell expands it: it names no folder on this host."""
    from gateway.session_context_refs import _inbound_cwd
    (host / "project").mkdir()
    (host / "project" / "notes.txt").write_text("PROJECT-FILE")
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setenv("TERMINAL_CWD", cwd)
    text = await _expand("@file:notes.txt")
    assert "Attached Context" not in text and "Context Warnings" in text
    assert not Path(_inbound_cwd(object.__new__(GatewayRunner), CHAT)).expanduser().exists()
    # A served profile reads its own config.yaml, where a bare ``~`` would be YAML's null.
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.delenv("TERMINAL_CWD")
    profile = host / ".hermes" / "profiles" / "work"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text(f"terminal:\n  backend: ssh\n  cwd: '{cwd}'\n")
    with bind_state(scope_for_profile(profile), secrets={}):
        text = await _expand("@file:notes.txt")
        assert "Attached Context" not in text and "Context Warnings" in text


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["docker", "ssh"])
@pytest.mark.parametrize("cwd", ["project", "./", "./.", "  "])
async def test_a_relative_folder_is_not_read_from_the_gateways_working_directory(host, monkeypatch, backend, cwd):
    """ssh reads it in the remote user's home, a container ignores it: neither means this process's cwd."""
    (host / "project").mkdir()
    (host / "project" / "notes.txt").write_text("PROJECT-FILE")
    monkeypatch.setenv("TERMINAL_ENV", backend)
    monkeypatch.setenv("TERMINAL_CWD", cwd)
    for reference in ["@file:notes.txt", "@folder:.", "@diff"]:
        text = await _expand(reference)
        assert "Attached Context" not in text and "Context Warnings" in text, reference


@pytest.fixture
def mounting(host, monkeypatch):
    """Docker binds the folder the gateway was started in (``docker_mount_cwd_to_workspace``)."""
    project = host / "project"
    (project / "sub").mkdir(parents=True)
    (project / "notes.txt").write_text("PROJECT-FILE")
    (project / "sub" / "notes.txt").write_text("SUB-FILE")
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true")
    monkeypatch.chdir(project)
    return project


@pytest.mark.asyncio
@pytest.mark.parametrize("cwd, attached", [
    (None, "PROJECT-FILE"), ("", "PROJECT-FILE"), ("./", "PROJECT-FILE"), ("sub", "SUB-FILE"),
])
async def test_a_mounted_launch_folder_is_still_read(host, mounting, monkeypatch, cwd, attached):
    if cwd is not None:
        monkeypatch.setenv("TERMINAL_CWD", cwd)
    assert attached in await _expand("@file:notes.txt")
    outside = await _expand("@file:~/notes.txt")
    assert "Attached Context" not in outside and "Context Warnings" in outside


@pytest.mark.asyncio
async def test_a_served_profiles_mounted_launch_folder_is_still_read(host, mounting, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.delenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE")
    profile = host / ".hermes" / "profiles" / "work"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("terminal:\n  backend: docker\n  docker_mount_cwd_to_workspace: true\n")
    with bind_state(scope_for_profile(profile), secrets={}):
        assert "PROJECT-FILE" in await _expand("@file:~/project/notes.txt")


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["home", "per-session", "per-session-spelling", "ssh"])
async def test_a_launch_folder_docker_does_not_mount_is_not_read(host, mounting, monkeypatch, case):
    if case == "home":  # the terminal refuses to bind a home
        monkeypatch.chdir(host)
    elif case == "per-session":  # only a workspace the session itself registered is bound
        monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "false")
    elif case == "per-session-spelling":  # the terminal does not read "on" as true
        monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "on")
    else:
        monkeypatch.setenv("TERMINAL_ENV", "ssh")
    text = await _expand("@file:notes.txt")
    assert "Attached Context" not in text and "Context Warnings" in text
