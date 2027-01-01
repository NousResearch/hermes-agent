"""Config and factory coverage for the optional, pinned Daytona SDK. No remote calls."""

import json
from unittest.mock import MagicMock

import pytest

from terminal_backends.lifecycle import _create_configured_env
from tests.terminal_backends.test_daytona_environment import _make_sandbox
from tools.terminal_tool import _get_env_config


@pytest.mark.parametrize("mode", ["image", "snapshot"])
def test_daytona_create_params_against_installed_sdk(monkeypatch, mode):
    sdk = pytest.importorskip("daytona")
    # Real config, params, query and volume models. Only the client transport is replaced.
    client = MagicMock(spec=sdk.Daytona)
    client.get.side_effect = sdk.DaytonaNotFoundError("absent")
    client.list.return_value = iter(())
    client.create.return_value = _make_sandbox()
    monkeypatch.setattr(sdk, "Daytona", lambda config: client)
    monkeypatch.setattr("terminal_backends.daytona.ensure_lazy_dep", lambda extra: None)
    monkeypatch.setattr("terminal_backends.daytona.iter_sync_files", lambda *args: [])
    monkeypatch.setattr("terminal_backends.daytona.FileSyncManager.sync_back", lambda self: None)
    monkeypatch.setenv("TERMINAL_ENV", "daytona")
    monkeypatch.setenv("TERMINAL_DAYTONA_CREATE_MODE", mode)
    monkeypatch.setenv("TERMINAL_DAYTONA_SNAPSHOT", "build-tools")
    monkeypatch.setenv("TERMINAL_DAYTONA_LANGUAGE", "TypeScript")
    monkeypatch.setenv("TERMINAL_DAYTONA_GPU", "2")
    monkeypatch.setenv("TERMINAL_DAYTONA_AUTO_DELETE_INTERVAL", "45")
    monkeypatch.setenv("TERMINAL_DAYTONA_VOLUME_MOUNTS", json.dumps([
        {"volume_id": "vol", "mount_path": "/workspace", "subpath": "project"}]))

    config = _get_env_config()
    env = _create_configured_env(config, "daytona", image="python:3", cwd="/root", timeout=30,
                                 task_id="task", host_cwd=None)
    try:
        query, = client.list.call_args.args
        assert isinstance(query, sdk.ListSandboxesQuery)
        params, = client.create.call_args.args
        assert params.labels == query.labels
        assert params.language == "typescript"
        volume, = params.volumes
        assert isinstance(volume, sdk.VolumeMount)
        assert (volume.volume_id, volume.mount_path, volume.subpath) == ("vol", "/workspace", "project")
        if mode == "image":
            assert isinstance(params, sdk.CreateSandboxFromImageParams)
            assert params.image == "python:3" and params.resources.gpu == 2
            assert params.auto_delete_interval == 0
        else:
            assert isinstance(params, sdk.CreateSandboxFromSnapshotParams)
            assert params.snapshot == "build-tools" and params.auto_delete_interval == 45
            assert not {"image", "resources"}.intersection(params.model_dump())
    finally:
        env.cleanup()
