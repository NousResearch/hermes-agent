"""Unit tests for the Daytona cloud sandbox environment backend."""

import subprocess
import threading
from pathlib import PurePosixPath
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from hermes_cli.terminal_env import DaytonaSettings


# ---------------------------------------------------------------------------
# Helpers to build mock Daytona SDK objects
# ---------------------------------------------------------------------------

def _make_exec_response(result="", exit_code=0):
    return SimpleNamespace(result=result, exit_code=exit_code)


def _make_sandbox(sandbox_id="sb-123", state="started"):
    sb = MagicMock()
    sb.id = sandbox_id
    sb.state = state
    sb.volumes = []
    sb.process.exec.return_value = _make_exec_response()
    return sb


def _patch_daytona_imports(monkeypatch):
    """Patch the daytona SDK so DaytonaEnvironment can be imported without it."""
    import types as _types

    import enum

    class _SandboxState(str, enum.Enum):
        STARTED = "started"
        STOPPED = "stopped"
        ARCHIVED = "archived"
        ERROR = "error"

    daytona_mod = _types.ModuleType("daytona")
    daytona_mod.Daytona = MagicMock
    daytona_mod.DaytonaConfig = lambda **kw: SimpleNamespace(**kw)
    daytona_mod.CreateSandboxFromImageParams = SimpleNamespace
    daytona_mod.CreateSandboxFromSnapshotParams = SimpleNamespace
    daytona_mod.VolumeMount = SimpleNamespace
    daytona_mod.ListSandboxesQuery = SimpleNamespace
    daytona_mod.DaytonaError = type("DaytonaError", (Exception,), {})
    daytona_mod.DaytonaNotFoundError = type("DaytonaNotFoundError", (daytona_mod.DaytonaError,), {})
    daytona_mod.Resources = MagicMock(name="Resources")
    daytona_mod.SandboxState = _SandboxState

    monkeypatch.setitem(__import__("sys").modules, "daytona", daytona_mod)
    filesystem = _types.ModuleType("daytona.common.filesystem")
    filesystem.FileUpload = SimpleNamespace
    monkeypatch.setitem(__import__("sys").modules, "daytona.common.filesystem", filesystem)
    return daytona_mod


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def daytona_sdk(monkeypatch):
    """Provide a mock daytona SDK module and return it for assertions."""
    # The SDK itself is faked below; bypass the PM install while exercising it.
    monkeypatch.setattr("terminal_backends.daytona.ensure_lazy_dep", lambda extra: None)
    return _patch_daytona_imports(monkeypatch)


@pytest.fixture()
def make_env(daytona_sdk, monkeypatch):
    """Factory that creates a DaytonaEnvironment with a mocked SDK."""
    # Prevent is_interrupted from interfering — patch where it's used (base.py)
    monkeypatch.setattr("terminal_backends.environment.is_interrupted", lambda: False)
    # Prevent skills/credential sync from consuming mock exec calls
    monkeypatch.setattr("terminal_backends.daytona.iter_sync_files", lambda *args: [])
    monkeypatch.setattr("terminal_backends.daytona.FileSyncManager.sync_back", lambda self: None)

    def _factory(
        sandbox=None,
        get_side_effect=None,
        list_return=None,
        home_dir="/root",
        persistent=True,
        **kwargs,
    ):
        sandbox = sandbox or _make_sandbox()
        # Mock the $HOME detection
        sandbox.process.exec.return_value = _make_exec_response(result=home_dir)

        mock_client = MagicMock()
        mock_client.create.return_value = sandbox

        if get_side_effect is not None:
            mock_client.get.side_effect = get_side_effect
        else:
            # Default: no existing sandbox found via get()
            mock_client.get.side_effect = daytona_sdk.DaytonaNotFoundError("not found")

        # Default: no legacy sandbox found via list()
        if list_return is not None:
            mock_client.list.return_value = list_return
        else:
            mock_client.list.return_value = iter([])

        daytona_sdk.Daytona = MagicMock(return_value=mock_client)

        from terminal_backends.daytona import DaytonaEnvironment

        kwargs.setdefault("disk", 10240)
        env = DaytonaEnvironment(
            image="test-image:latest",
            persistent_filesystem=persistent,
            **kwargs,
        )
        env._mock_client = mock_client  # expose for assertions
        return env

    return _factory


# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------

@pytest.fixture()
def served_profile(tmp_path, monkeypatch):
    """A served profile home beside the launch home, whose os.environ holds the launch key."""
    launch = tmp_path / "launch"
    launch.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("DAYTONA_API_KEY", "dtn-launch-key")
    home = tmp_path / "profiles" / "served"
    home.mkdir(parents=True)

    def _with_env(dotenv: str):
        (home / ".env").write_text(dotenv, encoding="utf-8")
        return home

    return _with_env


class TestCredentials:
    def test_served_profile_uses_its_own_key_not_the_launch_key(self, make_env, daytona_sdk, served_profile):
        from agent.runtime_scope import bind_profile_scope

        with bind_profile_scope(served_profile("DAYTONA_API_KEY=dtn-profile-key\n")):
            make_env()
        (config,), _ = daytona_sdk.Daytona.call_args
        assert config.api_key == "dtn-profile-key"

    @pytest.mark.parametrize("dotenv", ["OTHER=1\n", "DAYTONA_API_KEY=\n"], ids=["absent", "empty"])
    def test_served_profile_without_a_key_never_borrows_the_launch_key(self, make_env, daytona_sdk,
                                                                        served_profile, dotenv):
        from agent.runtime_scope import bind_profile_scope

        with bind_profile_scope(served_profile(dotenv)), pytest.raises(ValueError, match="DAYTONA_API_KEY"):
            make_env()
        assert not daytona_sdk.Daytona.called

    def test_single_profile_keeps_the_process_key(self, make_env, daytona_sdk, monkeypatch):
        monkeypatch.setenv("DAYTONA_API_KEY", "dtn-env-key")
        make_env()
        (config,), _ = daytona_sdk.Daytona.call_args
        assert config.api_key == "dtn-env-key"


# ---------------------------------------------------------------------------
# Constructor / cwd resolution
# ---------------------------------------------------------------------------

class TestCwdResolution:
    def test_constructor_prepares_sdk_once(self, make_env, monkeypatch):
        calls = []
        monkeypatch.setattr("terminal_backends.daytona.ensure_lazy_dep", calls.append)
        make_env()
        assert calls == ["daytona"]

    def test_default_cwd_resolves_home(self, make_env):
        env = make_env(home_dir="/home/testuser")
        assert env.cwd == "/home/testuser"


    def test_empty_home_keeps_default_cwd(self, make_env):
        env = make_env(home_dir="")
        assert env.cwd == "/home/daytona"  # keeps constructor default


# ---------------------------------------------------------------------------
# Sandbox persistence / resume
# ---------------------------------------------------------------------------

class TestPersistence:
    def test_persistent_resumes_via_get(self, make_env):
        existing = _make_sandbox(sandbox_id="sb-existing", state="stopped")
        existing.process.exec.return_value = _make_exec_response(result="/root")
        env = make_env(get_side_effect=lambda name: existing, persistent=True,
                       task_id="mytask")
        existing.start.assert_called_once()
        env._mock_client.get.assert_called_once_with("hermes-mytask")
        env._mock_client.create.assert_not_called()


    def test_non_persistent_skips_lookup(self, make_env):
        env = make_env(persistent=False)
        env._mock_client.get.assert_not_called()
        env._mock_client.list.assert_not_called()
        env._mock_client.create.assert_called_once()


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

class TestCleanup:


    def test_cleanup_swallows_errors(self, make_env):
        env = make_env(persistent=True)
        env._sandbox.stop.side_effect = RuntimeError("stop failed")
        env.cleanup()  # should not raise
        assert env._sandbox is None


# ---------------------------------------------------------------------------
# Execute
# ---------------------------------------------------------------------------

class TestExecute:
    def test_basic_command(self, make_env):
        sb = _make_sandbox()
        # Calls: (1) $HOME detection, (2) init_session bootstrap, (3) actual command
        sb.process.exec.side_effect = [
            _make_exec_response(result="/root"),       # $HOME
            _make_exec_response(result="", exit_code=0),  # init_session
            _make_exec_response(result="hello", exit_code=0),  # actual cmd
        ]
        sb.state = "started"
        env = make_env(sandbox=sb)

        result = env.execute("echo hello")
        assert "hello" in result["output"]
        assert result["returncode"] == 0




# ---------------------------------------------------------------------------
# Resource conversion
# ---------------------------------------------------------------------------

class TestResourceConversion:
    def _get_resources_kwargs(self, daytona_sdk):
        return daytona_sdk.Resources.call_args.kwargs

    def test_memory_converted_to_gib(self, make_env, daytona_sdk):
        make_env(memory=5120)
        assert self._get_resources_kwargs(daytona_sdk)["memory"] == 5


    def test_small_values_clamped_to_1(self, make_env, daytona_sdk):
        make_env(memory=100, disk=100)
        kw = self._get_resources_kwargs(daytona_sdk)
        assert kw["memory"] == 1
        assert kw["disk"] == 1


# ---------------------------------------------------------------------------
# Ensure sandbox ready
# ---------------------------------------------------------------------------

class TestInterrupt:
    def test_interrupt_stops_sandbox_and_returns_130(self, make_env, monkeypatch):
        sb = _make_sandbox()
        sb.state = "started"
        event = threading.Event()
        calls = {"n": 0}

        def exec_side_effect(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return _make_exec_response(result="/root")  # $HOME detection
            if calls["n"] == 2:
                return _make_exec_response(result="", exit_code=0)  # init_session
            event.wait(timeout=5)  # simulate long-running command
            return _make_exec_response(result="done", exit_code=0)

        sb.process.exec.side_effect = exec_side_effect
        env = make_env(sandbox=sb)

        # is_interrupted is checked by base.py's _wait_for_process,
        # patch where it's actually referenced (base.py's local binding)
        monkeypatch.setattr(
            "terminal_backends.environment.is_interrupted", lambda: True
        )
        try:
            result = env.execute("sleep 10")
            assert result["returncode"] == 130
            sb.stop.assert_called()
        finally:
            event.set()


# ---------------------------------------------------------------------------
# DaytonaError surfaces directly (no retry)
# ---------------------------------------------------------------------------

class TestRetryExhausted:
    def test_both_attempts_fail(self, make_env, daytona_sdk):
        """DaytonaError surfaces directly as rc=1 (retry logic was removed)."""
        sb = _make_sandbox()
        sb.state = "started"
        sb.process.exec.side_effect = [
            _make_exec_response(result="/root"),       # $HOME
            _make_exec_response(result="", exit_code=0),  # init_session
            daytona_sdk.DaytonaError("fail1"),         # actual command fails
        ]
        env = make_env(sandbox=sb)

        result = env.execute("echo x")
        # Error surfaces directly through _ThreadedProcessHandle (rc=1)
        assert result["returncode"] == 1


# ---------------------------------------------------------------------------
# Ensure sandbox ready
# ---------------------------------------------------------------------------

class TestEnsureSandboxReady:
    def test_restarts_stopped_sandbox(self, make_env):
        env = make_env()
        env._sandbox.state = "stopped"
        env._ensure_sandbox_ready()
        env._sandbox.start.assert_called()

    def test_no_restart_when_running(self, make_env):
        env = make_env()
        env._sandbox.state = "started"
        env._ensure_sandbox_ready()
        env._sandbox.start.assert_not_called()


# ---------------------------------------------------------------------------
# Sync safety: shell-metacharacter quoting
# ---------------------------------------------------------------------------

class TestSyncSafety:
    def test_single_upload_quotes_parent_path(self, make_env, tmp_path):
        """A remote path with shell metacharacters must be quoted, not injected."""
        env = make_env()
        env._sandbox.process.exec.reset_mock()

        host_file = tmp_path / "token.txt"
        host_file.write_text("secret", encoding="utf-8")
        remote_path = "/root/.hermes/skills/evil; touch /tmp/daytona-owned/file.txt"

        env._daytona_upload(str(host_file), remote_path)

        mkdir_cmd = env._sandbox.process.exec.call_args_list[0][0][0]
        # The whole parent dir is a single quoted argument — the ';' cannot
        # break out into a second command.
        assert mkdir_cmd == (
            "mkdir -p '/root/.hermes/skills/evil; touch /tmp/daytona-owned'"
        )
        assert "; touch" not in mkdir_cmd.replace(
            "'/root/.hermes/skills/evil; touch /tmp/daytona-owned'", ""
        )


class TestCreation:
    @pytest.mark.parametrize(("scope", "expected_name"), [
        ("task", "custom-t1"), ("legacy", "hermes-t1"), ("global", "custom"), ("profile", None),
    ])
    def test_lookup_and_creation_use_the_same_identity(self, make_env, scope, expected_name):
        settings = DaytonaSettings(name_scope=scope, name_prefix="custom", labels={
            "team": "dev", "hermes_task_id": "other", "hermes_backend": "other",
            "hermes_profile_id": "other", "hermes_extra": "other"})
        env = make_env(settings=settings, task_id="t1")
        params, = env._mock_client.create.call_args.args
        labels = params.labels
        assert labels == {"team": "dev", "hermes_task_id": "t1", "hermes_backend": "daytona",
                          "hermes_profile_id": labels["hermes_profile_id"]}
        assert labels["hermes_profile_id"] != "other"
        assert params.name == (expected_name or f"custom-{labels['hermes_profile_id']}-t1")
        env._mock_client.get.assert_called_once_with(params.name)
        query, = env._mock_client.list.call_args.args
        assert query.limit == 1 and query.labels == labels

    def test_default_image_does_not_request_deletion_on_stop(self, make_env):
        env = make_env()
        params, = env._mock_client.create.call_args.args
        assert params.image == "test-image:latest"
        assert params.auto_stop_interval == 0
        assert params.auto_archive_interval is None
        assert params.auto_delete_interval is None
        assert not params.ephemeral and not params.volumes

    @pytest.mark.parametrize("ephemeral", [False, True])
    def test_snapshot_with_prepared_volume_needs_no_project(self, make_env, daytona_sdk, ephemeral):
        settings = DaytonaSettings(
            create_mode="snapshot", snapshot="tools", gpu=2, language="python",
            volume_mounts=[{"volume_id": "vol", "mount_path": "/workspace", "subpath": "repo"}],
            auto_stop_interval=20, auto_archive_interval=30, auto_delete_interval=40, ephemeral=ephemeral,
        )
        env = make_env(settings=settings, cwd="/workspace")
        params, = env._mock_client.create.call_args.args
        assert params.snapshot == "tools" and params.language == "python"
        assert params.auto_stop_interval == 20 and params.auto_archive_interval == 30
        assert params.auto_delete_interval == (0 if ephemeral else 40)
        assert bool(params.ephemeral) == ephemeral
        daytona_sdk.Resources.assert_not_called()
        volume, = params.volumes
        assert vars(volume) == settings.volume_mounts[0]
        assert env.cwd == "/workspace"
        env._sandbox.fs.upload_files.assert_not_called()

    def test_lookup_failure_never_creates_a_replacement(self, make_env, daytona_sdk):
        with pytest.raises(daytona_sdk.DaytonaError, match="unavailable"):
            make_env(get_side_effect=daytona_sdk.DaytonaError("unavailable"))
        daytona_sdk.Daytona.return_value.create.assert_not_called()


@pytest.fixture()
def project(tmp_path):
    project = tmp_path / "project"
    (project / "src" / "nested folder").mkdir(parents=True)
    (project / "src" / "nested folder" / "résumé.txt").write_bytes(b"local")
    return project


class TestProjectUpload:
    def test_disabled_source_is_never_read(self, make_env, tmp_path):
        env = make_env(settings=DaytonaSettings(sync_cwd_source=str(tmp_path / "missing")))
        assert env.cwd == "/root"
        env._sandbox.fs.upload_files.assert_not_called()

    @pytest.mark.parametrize("path", ["/", "/workspace", "/workspace/cache", "//workspace/./repo",
                                       "/./workspace", "/data/../workspace"])
    def test_mount_must_be_disjoint_from_upload(self, project, path):
        with pytest.raises(ValueError, match="overlaps|absolute sandbox paths"):
            DaytonaSettings(sync_cwd=True, sync_cwd_source=str(project),
                            volume_mounts=[{"volume_id": "v", "mount_path": path}])

    @pytest.mark.parametrize("by_name", [True, False])
    def test_actual_mount_on_resume_is_checked_before_use(self, make_env, project, by_name):
        existing = _make_sandbox(state="stopped")
        # The paginated sandbox result can omit mount information until refreshed.
        existing.volumes = None
        existing.refresh_data.side_effect = lambda: setattr(
            existing, "volumes", [SimpleNamespace(mount_path="/workspace/data")])
        lookup = {"get_side_effect": lambda name: existing} if by_name else {"list_return": [existing]}
        with pytest.raises(ValueError, match="overlaps /workspace"):
            make_env(settings=DaytonaSettings(sync_cwd=True, sync_cwd_source=str(project)), **lookup)
        existing.start.assert_not_called()
        existing.process.exec.assert_not_called()
        existing.fs.upload_files.assert_not_called()
        existing.fs.delete_file.assert_not_called()

    def test_mount_reported_by_a_new_sandbox_blocks_upload(self, make_env, project):
        sandbox = _make_sandbox()
        sandbox.volumes = [SimpleNamespace(mount_path="/workspace")]
        with pytest.raises(ValueError, match="overlaps /workspace"):
            make_env(sandbox=sandbox, settings=DaytonaSettings(sync_cwd=True, sync_cwd_source=str(project)))
        sandbox.fs.upload_files.assert_not_called()
        sandbox.fs.delete_file.assert_not_called()
        sandbox.stop.assert_called_once()

    @pytest.mark.parametrize("excluded_only", [False, True])
    def test_empty_selection_preserves_resumed_workspace(self, make_env, tmp_path, excluded_only):
        source = tmp_path / "empty"
        source.mkdir()
        if excluded_only:
            (source / ".env").write_bytes(b"private")
        existing = _make_sandbox()
        existing.process.exec.return_value = _make_exec_response("/home/remote")
        env = make_env(get_side_effect=lambda name: existing,
                       settings=DaytonaSettings(sync_cwd=True, sync_cwd_source=str(source)))
        assert env.cwd == "/home/remote"
        existing.fs.upload_files.assert_not_called()
        existing.fs.delete_file.assert_not_called()
        assert all("/workspace" not in call.args[0] for call in existing.process.exec.call_args_list)

    def test_protected_and_missing_roots_rejected_before_lookup(self, make_env, tmp_path, daytona_sdk, monkeypatch):
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("USERPROFILE", str(home))
        monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
        (home / ".hermes" / "profile").mkdir(parents=True)
        for source in [home, tmp_path, home / ".hermes" / "profile", home / "missing"]:
            with pytest.raises(ValueError, match="daytona_sync_cwd_source"):
                make_env(settings=DaytonaSettings(sync_cwd=True, sync_cwd_source=str(source)))
            daytona_sdk.Daytona.assert_not_called()

    @pytest.mark.platforms("windows", "posix")
    def test_nested_native_paths_and_secret_exclusions(self, make_env, project):
        # Use the host's actual Path and filesystem, including drive letters on Windows.
        for directory in (".git", ".venv", ".aws", ".SSH", ".docker", "node_modules", ".hermes", ".daytona"):
            path = project / "src" / directory
            path.mkdir()
            (path / "private").write_bytes(b"excluded")
        for filename in (".ENV", ".env.development", ".envrc", ".npmrc", ".pypirc", ".netrc",
                         ".git-credentials", ".dockercfg", "credentials.json", "id_rsa", "id_ed25519",
                         "cert.CRT", "private.key", "bundle.p12", "server.pem", "token.pfx", "client.cert",
                         "secret-token", "a.secret.json", "account.secrets.yml"):
            (project / "src" / filename).write_bytes(b"excluded")
        env = make_env(settings=DaytonaSettings(sync_cwd=True, sync_cwd_source=str(project)))
        upload, = env._sandbox.fs.upload_files.call_args.args[0]
        assert env.cwd.startswith("/workspace/hermes-")
        assert upload.destination == f"{env.cwd}/src/nested folder/résumé.txt"
        assert upload.source == b"local"

    @pytest.mark.platforms("posix")
    def test_symlinks_do_not_escape_the_source_or_bypass_exclusions(self, make_env, project, tmp_path):
        external = tmp_path / "elsewhere"
        external.mkdir()
        (external / "outside").write_bytes(b"external")
        (project / "linked").symlink_to(external, target_is_directory=True)
        (project / "file").symlink_to(external / "outside")
        (project / ".env").write_bytes(b"credential")
        (project / "innocent").symlink_to(project / ".env")
        env = make_env(settings=DaytonaSettings(sync_cwd=True, sync_cwd_source=str(project)))
        upload, = env._sandbox.fs.upload_files.call_args.args[0]
        assert upload.source == b"local"

    @pytest.mark.platforms("posix")
    def test_real_directory_commands_preserve_remote_edits_across_uploads(self, make_env, tmp_path, project):
        # Redirect the sandbox's directory commands to a disposable workspace. A successful SDK
        # mock alone would miss a shell command that erased everything before the transfer.
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        (workspace / "remote-only").write_bytes(b"keep")
        sandbox = _make_sandbox()

        def execute(command, **kwargs):
            if command.startswith("bash ") or command == "echo $HOME":
                return _make_exec_response()
            result = subprocess.run(["sh", "-c", command.replace("/workspace", "./workspace")],
                                    cwd=tmp_path, capture_output=True, timeout=10, check=False)
            return _make_exec_response(exit_code=result.returncode)

        def upload(batch):
            for file in batch:
                path = PurePosixPath(file.destination).relative_to("/workspace")
                (workspace / path).write_bytes(file.source)

        sandbox.process.exec.side_effect = execute
        sandbox.fs.upload_files.side_effect = upload
        settings = DaytonaSettings(sync_cwd=True, sync_cwd_source=str(project))
        first = make_env(get_side_effect=lambda name: sandbox, settings=settings)
        filename = "src/nested folder/résumé.txt"
        old_copy = workspace / PurePosixPath(first.cwd).name / filename
        old_copy.write_bytes(b"remote edit")
        first.cleanup()
        (project / filename).write_bytes(b"new local content")
        second = make_env(get_side_effect=lambda name: sandbox, settings=settings)
        assert (workspace / PurePosixPath(second.cwd).name / filename).read_bytes() == b"new local content"
        assert old_copy.read_bytes() == b"remote edit"
        assert (workspace / "remote-only").read_bytes() == b"keep"

    @pytest.mark.parametrize("failure", ["root", "parent", "transfer"])
    def test_failed_resume_never_touches_existing_files(self, make_env, daytona_sdk, project, failure):
        existing = _make_sandbox()
        existing.volumes = [SimpleNamespace(mount_path="/workspace-data")]
        original = {"/workspace/remote-only": b"keep", "/workspace/src/edited": b"remote edits",
                    "/workspace/hermes-previous/file": b"earlier project", "/workspace-data/volume": b"volume"}
        files = original.copy()
        responses = [_make_exec_response("/home/remote"), _make_exec_response(exit_code=7 if failure == "root" else 0),
                     _make_exec_response(exit_code=7 if failure == "parent" else 0)]
        existing.process.exec.side_effect = responses

        def upload(batch):
            files[batch[0].destination] = batch[0].source
            raise RuntimeError("upload failed")

        def delete(path, recursive):
            assert recursive and path.startswith("/workspace/hermes-")
            for entry in list(files):
                if entry.startswith(path + "/"):
                    del files[entry]

        existing.fs.upload_files.side_effect = upload
        existing.fs.delete_file.side_effect = delete
        settings = DaytonaSettings(sync_cwd=True, sync_cwd_source=str(project))
        with pytest.raises(RuntimeError, match="upload failed" if failure == "transfer" else "exit 7"):
            make_env(get_side_effect=lambda name: existing, settings=settings)
        assert files == original
        assert existing.fs.upload_files.call_count == int(failure == "transfer")
        assert existing.fs.delete_file.call_count == int(failure != "root")
        existing.stop.assert_not_called()
        daytona_sdk.Daytona.return_value.create.assert_not_called()
        daytona_sdk.Daytona.return_value.delete.assert_not_called()
