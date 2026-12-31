"""A cached terminal environment is reused only when it runs on the backend the call resolves to.

The env cache is keyed by session/profile context, the backend by the terminal policy bound for
the call. When an env created under one policy (a local env) sits under the key an ssh-configured
call resolves to, the terminal, file and execute_code paths must not run in it: they create the
planned backend's env instead. These tests drive the real plan resolution and cache lookups; only
the ssh builder is replaced, so nothing connects anywhere.
"""

import json
import time

import pytest

from terminal_backends import backends
from terminal_backends.lifecycle import get_active_env
from tools import code_execution_tool, terminal_tool
from tools.builtin.files import tool as file_tools


class StubEnv:
    """Execution environment stand-in that records what ran in it."""

    def __init__(self, env_type: str, marker: str):
        self.env_type = env_type
        self.marker = marker
        self.cwd = "/tmp"
        self.calls: list[str] = []
        self.cleaned_up = False

    def execute(self, command, **_kwargs):
        self.calls.append(command)
        return {"output": self.marker, "returncode": 0}

    def cleanup(self):
        self.cleaned_up = True


class LocalStubEnv(StubEnv):
    """Named like ``LocalEnvironment``: path resolution infers a cached env's backend from its class name."""


@pytest.fixture
def ssh_profile(monkeypatch):
    """The call's terminal policy says ssh; a local env is already cached under the call's key."""
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setenv("TERMINAL_SSH_HOST", "example.invalid")
    monkeypatch.setenv("TERMINAL_SSH_USER", "example")
    for name in ("_active_environments", "_last_activity", "_creation_locks", "_task_env_overrides",
                 "_session_cwd", "_container_aliases"):
        monkeypatch.setattr(terminal_tool, name, {})
    monkeypatch.setattr(file_tools, "_file_ops_cache", {})
    built: list[StubEnv] = []

    def build_ssh(**_kwargs):
        built.append(StubEnv("ssh", "ran-on-ssh"))
        return built[-1]

    monkeypatch.setitem(backends._ENV_BUILDERS, "ssh", build_ssh)
    key = terminal_tool._resolve_container_task_id(None)
    local = LocalStubEnv("local", "ran-on-host")
    terminal_tool._active_environments[key] = local
    terminal_tool._last_activity[key] = time.time()
    return key, local, built


def test_terminal_does_not_run_in_a_cached_env_on_another_backend(ssh_profile):
    key, local, built = ssh_profile

    result = json.loads(terminal_tool.terminal_tool("echo marker"))

    assert result["output"] == "ran-on-ssh"
    assert local.calls == []
    assert [env.calls for env in built] == [["echo marker"]]
    assert terminal_tool._active_environments[key] is built[0]
    # Another caller may still hold the displaced env: it is not torn down under it.
    assert local.cleaned_up is False


def test_terminal_reuses_a_cached_env_on_the_planned_backend(ssh_profile):
    key, _local, built = ssh_profile
    cached_ssh = StubEnv("ssh", "ran-on-cached-ssh")
    terminal_tool._active_environments[key] = cached_ssh

    result = json.loads(terminal_tool.terminal_tool("echo marker"))

    assert result["output"] == "ran-on-cached-ssh"
    assert built == []


def test_file_tools_do_not_use_a_cached_env_on_another_backend(ssh_profile):
    key, local, built = ssh_profile
    # A file-ops wrapper built on the local env is cached too (the fast path).
    file_tools._file_ops_cache[key] = file_tools.ShellFileOperations(local)

    ops = file_tools._get_file_ops("default")

    assert len(built) == 1 and ops.env is built[0]
    assert terminal_tool._active_environments[key] is built[0]


def test_a_displaced_file_ops_wrapper_does_not_hand_its_host_cwd_to_the_planned_backend(
        ssh_profile, monkeypatch):
    key, local, built = ssh_profile
    local.cwd = "/srv/host-only-dir"
    file_tools._file_ops_cache[key] = file_tools.ShellFileOperations(local)
    ssh_cwds: list[str | None] = []

    def build_ssh(**kwargs):
        ssh_cwds.append(kwargs.get("cwd"))
        built.append(StubEnv("ssh", "ran-on-ssh"))
        return built[-1]

    monkeypatch.setitem(backends._ENV_BUILDERS, "ssh", build_ssh)

    file_tools._get_file_ops("default")

    assert terminal_tool.get_session_cwd("default") is None
    assert ssh_cwds and "/srv/host-only-dir" not in ssh_cwds


def test_a_cleaned_up_file_ops_wrapper_on_the_planned_backend_still_rescues_its_cwd(ssh_profile):
    key, _local, built = ssh_profile
    gone = StubEnv("ssh", "ran-on-old-ssh")
    gone.cwd = "/remote/project"
    file_tools._file_ops_cache[key] = file_tools.ShellFileOperations(gone)
    del terminal_tool._active_environments[key]

    file_tools._get_file_ops("default")

    assert terminal_tool.get_session_cwd("default") == "/remote/project"
    assert len(built) == 1


def test_execute_code_and_env_readers_skip_a_cached_env_on_another_backend(ssh_profile):
    _key, local, built = ssh_profile

    assert get_active_env("default") is None
    env, env_type = code_execution_tool._get_or_create_env("default")

    assert env_type == "ssh"
    assert len(built) == 1 and env is built[0]
    assert get_active_env("default") is built[0]
    assert local.calls == []


def test_relative_paths_resolve_on_the_planned_backend_not_the_cached_one(ssh_profile):
    from terminal_backends.workspace_paths import _resolve_path_for_task

    # The ssh target's namespace (its home is not detected yet), never a directory on this host.
    assert str(_resolve_path_for_task("marker.txt", "default")) == "~/marker.txt"


def test_edit_preview_and_connector_staging_refuse_host_files_under_an_ssh_plan(ssh_profile, tmp_path):
    from agent.display import capture_local_edit_snapshot
    from tools.connectors.gateway.errors import ToolGatewayError
    from tools.connectors.gateway.file_paths import location

    host_file = tmp_path / "marker.txt"
    host_file.write_text("host contents\n", encoding="utf-8")

    assert capture_local_edit_snapshot("write_file", {"path": str(host_file)}, task_id="default") is None
    with pytest.raises(ToolGatewayError) as refused:
        location(str(host_file), "default", writing=False)
    assert refused.value.code == "FILE_NOT_ALLOWED"
