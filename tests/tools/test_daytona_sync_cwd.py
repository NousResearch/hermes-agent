"""Daytona settings must follow the profile, whichever tool creates its sandbox first."""

import json
from pathlib import PurePosixPath
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from hermes_cli.terminal_env import resolve_terminal_env
from terminal_backends.lifecycle import cleanup_vm, get_active_env
from terminal_backends.workspace_paths import _resolve_path_for_task
from tests.terminal_backends.test_daytona_environment import _make_sandbox, _patch_daytona_imports
from tools import code_execution_tool, terminal_tool
from tools.builtin.files import tool as file_tools


@pytest.fixture()
def client(monkeypatch):
    sdk = _patch_daytona_imports(monkeypatch)
    client = MagicMock()
    client.create.side_effect = lambda params: _make_sandbox()
    sdk.Daytona = MagicMock(return_value=client)
    monkeypatch.setattr("terminal_backends.daytona.ensure_lazy_dep", lambda extra: None)
    monkeypatch.setattr("terminal_backends.daytona.iter_sync_files", lambda *args: [])
    monkeypatch.setattr("terminal_backends.daytona.FileSyncManager.sync_back", lambda self: None)
    monkeypatch.setattr(terminal_tool, "_start_cleanup_thread", lambda: None)
    monkeypatch.setattr(terminal_tool, "_check_all_guards", lambda *args, **kw: {"approved": True})
    for attr in ("_active_environments", "_last_activity", "_creation_locks", "_session_cwd", "_task_env_overrides"):
        monkeypatch.setattr(terminal_tool, attr, {})
    monkeypatch.setattr(file_tools, "_file_ops_cache", {})
    monkeypatch.setattr(terminal_tool, "_terminal_config_bridge_attempted", True)
    yield sdk
    for env in terminal_tool._active_environments.values():
        env.cleanup()


def _create_with(creator):
    if creator == "terminal":
        result = json.loads(terminal_tool.terminal_tool("true"))
        assert result["exit_code"] == 0, result
        return get_active_env("default")
    if creator == "file_tools":
        return file_tools._get_file_ops().env
    return code_execution_tool._get_or_create_env("default")[0]


@pytest.mark.parametrize("creator", ["terminal", "file_tools", "execute_code"])
def test_config_yaml_reaches_daytona_sdk_across_profiles(creator, monkeypatch, tmp_path, client):
    from gateway.run import _profile_runtime_scope

    # No launch-profile setting, credential or project directory should leak into the second profile.
    monkeypatch.setenv("DAYTONA_API_KEY", "launch-only")
    monkeypatch.setenv("TERMINAL_DAYTONA_ENV_VARS", '{"OWNER":"ambient"}')
    monkeypatch.setenv("TERMINAL_DAYTONA_NETWORK_BLOCK_ALL", "true")
    monkeypatch.setenv("TERMINAL_DAYTONA_SYNC_CWD", "true")
    project = tmp_path / "project"
    (project / "src" / "nested").mkdir(parents=True)
    (project / "src" / "nested" / "file.txt").write_bytes(b"project data")
    homes = [tmp_path / "a", tmp_path / "b"]
    for home in homes:
        home.mkdir()
        terminal = {
            "backend": "daytona", "container_persistent": False,
            "daytona_create_mode": "snapshot", "daytona_snapshot": f"snapshot-{home.name}",
            "daytona_name_scope": "profile", "daytona_labels": {"owner": home.name},
        }
        if home == homes[0]:
            terminal.update({
                "daytona_env_vars": {"OWNER": "a"}, "daytona_auto_stop_interval": 30,
                "daytona_network_block_all": True, "daytona_network_allow_list": "10.0.0.0/8",
                "daytona_volume_mounts": [{"volume_id": "vol-a", "mount_path": "/data"}],
                "daytona_sync_cwd": True, "daytona_sync_cwd_source": str(project),
            })
        (home / "config.yaml").write_text(json.dumps({"terminal": terminal}), encoding="utf-8")

    envs = []
    for home in [*homes, homes[0]]:
        with _profile_runtime_scope(home, prepared_secret_scope={"DAYTONA_API_KEY": f"key-{home.name}"}):
            env = _create_with(creator)
            if envs and home == homes[0]:
                assert env is envs[0]
                continue
            envs.append(env)
            assert client.Daytona.call_args.args[0].api_key == f"key-{home.name}"
            params = client.Daytona.return_value.create.call_args.args[0]
            assert params.snapshot == f"snapshot-{home.name}"
            assert params.labels["owner"] == home.name
            assert str(home) not in params.name
            assert str(home) not in params.labels["hermes_task_id"]
            if home == homes[0]:
                assert params.env_vars == {"OWNER": "a"}
                assert params.auto_stop_interval == 30
                assert params.network_block_all and params.network_allow_list == "10.0.0.0/8"
                assert params.volumes[0].volume_id == "vol-a"
                assert params.volumes[0].mount_path == "/data"
                upload, = env._sandbox.fs.upload_files.call_args.args[0]
                assert upload.source == b"project data"
                assert PurePosixPath(env.cwd).parent == PurePosixPath("/workspace")
                assert upload.destination == f"{env.cwd}/src/nested/file.txt"
                assert _resolve_path_for_task("src/nested/file.txt") == PurePosixPath(upload.destination)
                if creator == "terminal":
                    assert f"builtin cd -- {env.cwd}" in env._sandbox.process.exec.call_args.args[0]
            else:
                assert not params.env_vars and not params.volumes
                assert not params.network_block_all and params.auto_stop_interval == 0
                env._sandbox.fs.upload_files.assert_not_called()
    calls = client.Daytona.return_value.create.call_args_list
    assert len(calls) == 2
    assert calls[0].args[0].name != calls[1].args[0].name


@pytest.mark.parametrize("cwd", ["/opt/repo", "/root", "/home/daytona", "/workspace"])
def test_successful_upload_preserves_explicit_remote_cwd(client, monkeypatch, tmp_path, cwd):
    project = tmp_path / "project"
    project.mkdir()
    (project / "file.txt").write_bytes(b"x")
    monkeypatch.setenv("TERMINAL_ENV", "daytona")
    monkeypatch.setenv("TERMINAL_CWD", cwd)
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "false")
    monkeypatch.setenv("TERMINAL_DAYTONA_SYNC_CWD", "true")
    monkeypatch.setenv("TERMINAL_DAYTONA_SYNC_CWD_SOURCE", str(project))

    config = terminal_tool._get_env_config()
    assert config["cwd"] == cwd and config["host_cwd"] is None
    env = _create_with("terminal")
    env._sandbox.fs.upload_files.assert_called_once()
    assert env.cwd == cwd
    assert f"builtin cd -- {cwd}" in env._sandbox.process.exec.call_args.args[0]


@pytest.mark.parametrize("cwd", ["~", "~/project"])
def test_remote_tilde_resolves_in_the_sandbox_for_file_and_shell_calls(client, monkeypatch, tmp_path, cwd):
    project = tmp_path / "project"
    project.mkdir()
    (project / "file.txt").write_bytes(b"local")
    resolved = resolve_terminal_env(raw_terminal={
        "backend": "daytona", "cwd": cwd, "daytona_sync_cwd": True, "daytona_sync_cwd_source": str(project)})
    for name, value in resolved.values.items():
        monkeypatch.setenv(name, value)
    sandbox = _make_sandbox()
    sandbox.process.exec.return_value = SimpleNamespace(result="/home/remote", exit_code=0)
    client.Daytona.return_value.get.return_value = sandbox
    remote = "/home/remote" + cwd[1:]
    assert _resolve_path_for_task("file.txt") == PurePosixPath(remote) / "file.txt"
    env = _create_with("terminal")
    assert env.cwd == remote
    assert str(tmp_path) not in sandbox.process.exec.call_args.args[0]
    sandbox.fs.upload_files.assert_called_once()


@pytest.mark.parametrize(("key", "value"), [
    ("LABELS", "[]"), ("LABELS", '{"user":true}'), ("ENV_VARS", '{"oops":"secret-value"'),
    ("ENV_VARS", "[]"), ("VOLUME_MOUNTS", "{}"), ("VOLUME_MOUNTS", '["bad"]'),
    ("VOLUME_MOUNTS", '[{"volume_id":"data","mount_path":"relative"}]'),
    ("NAME_SCOPE", "typo"), ("CREATE_MODE", "auto"), ("GPU", "abc"), ("NETWORK_BLOCK_ALL", "typo"),
])
def test_bad_daytona_config_reports_key_without_dumping_payload(client, monkeypatch, key, value):
    monkeypatch.setenv(f"TERMINAL_DAYTONA_{key}", value)
    monkeypatch.setenv("TERMINAL_ENV", "local")
    assert terminal_tool._get_env_config()["env_type"] == "local"
    monkeypatch.setenv("TERMINAL_ENV", "daytona")
    result = json.loads(terminal_tool.terminal_tool("true"))
    assert result["exit_code"] == -1
    assert f"terminal.daytona_{key.lower()}" in result["error"]
    assert "traceback" not in result and "secret-value" not in str(result)
    client.Daytona.assert_not_called()


def test_oversized_project_cannot_run_commands_in_previous_workspace(client, monkeypatch, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "one").write_bytes(b"ab")
    (project / "two").write_bytes(b"cd")
    monkeypatch.setattr("terminal_backends.daytona._PROJECT_LIMIT", 3)
    monkeypatch.setenv("TERMINAL_ENV", "daytona")
    monkeypatch.setenv("TERMINAL_DAYTONA_SYNC_CWD", "true")
    monkeypatch.setenv("TERMINAL_DAYTONA_SYNC_CWD_SOURCE", str(project))
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    assert terminal_tool._get_env_config()["cwd"] != "/workspace"
    result = json.loads(terminal_tool.terminal_tool("true"))
    assert result["exit_code"] == -1 and "100 MiB" in result["error"]
    client.Daytona.assert_not_called()
    assert not terminal_tool._active_environments


@pytest.mark.parametrize("creator", ["terminal", "file_tools", "execute_code"])
def test_session_resumes_in_the_new_upload_after_idle_cleanup(client, monkeypatch, tmp_path, creator):
    project = tmp_path / "project"
    project.mkdir()
    file = project / "file.txt"
    file.write_bytes(b"first")
    monkeypatch.setenv("TERMINAL_ENV", "daytona")
    monkeypatch.setenv("TERMINAL_DAYTONA_SYNC_CWD", "true")
    monkeypatch.setenv("TERMINAL_DAYTONA_SYNC_CWD_SOURCE", str(project))
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    sandbox = _make_sandbox()
    client.Daytona.return_value.get.return_value = sandbox
    previous = _create_with("terminal").cwd
    # The shell normally reports this in its cwd marker, which survives idle cleanup.
    terminal_tool.record_session_cwd("default", previous)
    cleanup_vm("default")
    file.write_bytes(b"second")
    env = _create_with(creator)
    assert env is _create_with("terminal")
    upload, = sandbox.fs.upload_files.call_args.args[0]
    assert upload.source == b"second"
    assert upload.destination == f"{env.cwd}/file.txt"
    assert env.cwd != previous
    assert _resolve_path_for_task("file.txt") == PurePosixPath(upload.destination)
    assert f"builtin cd -- {env.cwd}" in sandbox.process.exec.call_args.args[0]


def test_relative_file_call_alone_starts_in_the_uploaded_project(client, monkeypatch, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "file.txt").write_bytes(b"local")
    monkeypatch.setenv("TERMINAL_ENV", "daytona")
    monkeypatch.setenv("TERMINAL_DAYTONA_SYNC_CWD", "true")
    monkeypatch.setenv("TERMINAL_DAYTONA_SYNC_CWD_SOURCE", str(project))
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    sandbox = _make_sandbox()
    client.Daytona.return_value.get.return_value = sandbox
    resolved = _resolve_path_for_task("file.txt")
    upload, = sandbox.fs.upload_files.call_args.args[0]
    assert resolved == PurePosixPath(upload.destination)
    assert _create_with("execute_code").cwd == str(resolved.parent)


@pytest.mark.parametrize("creator", ["terminal", "file_tools"])
def test_failed_upload_on_resume_cannot_execute_or_cache_a_stale_workspace(client, monkeypatch, tmp_path, creator):
    project = tmp_path / "project"
    project.mkdir()
    (project / "file.txt").write_bytes(b"new")
    monkeypatch.setenv("TERMINAL_ENV", "daytona")
    monkeypatch.setenv("TERMINAL_DAYTONA_SYNC_CWD", "true")
    monkeypatch.setenv("TERMINAL_DAYTONA_SYNC_CWD_SOURCE", str(project))
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    sandbox = _make_sandbox()
    client.Daytona.return_value.get.return_value = sandbox
    sandbox.fs.upload_files.side_effect = RuntimeError("interrupted project upload")
    terminal_tool.record_session_cwd("default", "/workspace/hermes-" + "a" * 32)
    if creator == "terminal":
        result = json.loads(terminal_tool.terminal_tool("touch should-not-run"))
        assert result["exit_code"] == -1
    else:
        result = json.loads(file_tools.read_file_tool("should-not-run"))
    assert "interrupted project upload" in result["error"]
    assert all("should-not-run" not in call.args[0] for call in sandbox.process.exec.call_args_list)
    assert not terminal_tool._active_environments
    sandbox.stop.assert_not_called()
    sandbox.fs.upload_files.side_effect = None
    env = _create_with("terminal")
    assert f"builtin cd -- {env.cwd}" in sandbox.process.exec.call_args.args[0]
