"""Per-session docker container isolation (docker + container_persistent: false).

Two user-reported bugs on the docker terminal backend (desktop app, sandboxed
cybersecurity profile):

1. **Stale workspace mount leak** — a NEW chat's container carried the
   PREVIOUS session's workspace bind-mounted rw at /workspace, because the
   mount source was the process-global TERMINAL_CWD env var (written by the
   workspace picker, outliving the session that set it) and because every
   session collapsed onto one shared "default" container.

2. **Broken startup cd (exit 126)** — every command tried to
   ``cd /Users/<user>/...`` (a host path recorded as the session cwd by the
   desktop/TUI gateway) inside the container where it doesn't exist.

These tests pin the fix:

* ``container_persistent: false`` + docker ⇒ each session task_id is its own
  container key (fresh container per session); subagents share the parent's
  container via ``register_container_alias``.
* ``container_persistent: true`` (or any other backend) ⇒ legacy shared
  "default" container, unchanged.
* Mount resolution (``_resolve_task_host_cwd``) refuses process-global cwd
  sources under isolation; only the session's own attached workspace mounts.
* ``_resolve_command_cwd`` discards recorded host-path cwds on container
  backends instead of prefixing commands with an un-cd-able host path.
"""

import os

import pytest

from tools import terminal_tool
from terminal_backends import backends as terminal_tool_backends
from terminal_backends.lifecycle import is_persistent_env


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    """Isolate override/alias/cwd-record state and pin docker isolation env."""
    before_overrides = dict(terminal_tool._task_env_overrides)
    terminal_tool._task_env_overrides.clear()
    with terminal_tool._container_alias_lock:
        before_aliases = dict(terminal_tool._container_aliases)
        terminal_tool._container_aliases.clear()
    with terminal_tool._session_cwd_lock:
        before_cwd = dict(terminal_tool._session_cwd)
        terminal_tool._session_cwd.clear()
    # The config→env bridge is one-shot; mark it done so tests control env vars.
    monkeypatch.setattr(terminal_tool, "_terminal_config_bridge_attempted", True)
    yield
    terminal_tool._task_env_overrides.clear()
    terminal_tool._task_env_overrides.update(before_overrides)
    with terminal_tool._container_alias_lock:
        terminal_tool._container_aliases.clear()
        terminal_tool._container_aliases.update(before_aliases)
    with terminal_tool._session_cwd_lock:
        terminal_tool._session_cwd.clear()
        terminal_tool._session_cwd.update(before_cwd)


def _enable_isolation(monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "false")


def _disable_isolation(monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "true")


class TestSessionIsolationKeying:
    def test_persistent_true_keeps_shared_default(self, monkeypatch, tmp_path):
        _disable_isolation(monkeypatch)
        # The default profile's home stays on the shared "default" key (a named-profile
        # home would take the profile path, so run from a real default root).
        import hermes_constants

        root = hermes_constants._get_platform_default_hermes_home()  # conftest's per-test native root
        root.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("HERMES_HOME", str(root))
        assert terminal_tool._resolve_container_task_id("tui:sess-1") == "default"

    def test_persistent_false_keys_by_session(self, monkeypatch):
        _enable_isolation(monkeypatch)
        assert terminal_tool._resolve_container_task_id("tui:sess-1") == "tui:sess-1"

    def test_two_sessions_get_distinct_keys(self, monkeypatch):
        """The reported bug: session B must not land in session A's container."""
        _enable_isolation(monkeypatch)
        a = terminal_tool._resolve_container_task_id("tui:sess-a")
        b = terminal_tool._resolve_container_task_id("tui:sess-b")
        assert a != b

    def test_none_task_id_still_default_under_isolation(self, monkeypatch):
        _enable_isolation(monkeypatch)
        assert terminal_tool._resolve_container_task_id(None) == "default"

    def test_local_backend_unaffected(self, monkeypatch):
        monkeypatch.setenv("TERMINAL_ENV", "local")
        monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "false")
        assert terminal_tool._resolve_container_task_id("tui:sess-1") == "default"

    def test_rl_override_isolation_still_wins(self, monkeypatch):
        """Image/env_type overrides keep their own key in BOTH modes."""
        _enable_isolation(monkeypatch)
        terminal_tool.register_task_env_overrides(
            "bench-env", {"docker_image": "custom:latest"}
        )
        try:
            assert terminal_tool._resolve_container_task_id("bench-env") == "bench-env"
        finally:
            terminal_tool.clear_task_env_overrides("bench-env")

    def test_subagent_alias_resolves_to_parent(self, monkeypatch):
        """delegate_task children share the PARENT session's container."""
        _enable_isolation(monkeypatch)
        terminal_tool.register_container_alias("subagent-1", "tui:sess-a")
        assert terminal_tool._resolve_container_task_id("subagent-1") == "tui:sess-a"

    def test_subagent_alias_without_parent_falls_to_default(self, monkeypatch):
        _enable_isolation(monkeypatch)
        terminal_tool.register_container_alias("subagent-2", None)
        assert terminal_tool._resolve_container_task_id("subagent-2") == "default"

    def test_nested_alias_chain_resolves(self, monkeypatch):
        """Orchestrator child spawning its own worker: chain to the root session."""
        _enable_isolation(monkeypatch)
        terminal_tool.register_container_alias("child", "tui:sess-a")
        terminal_tool.register_container_alias("grandchild", "child")
        assert terminal_tool._resolve_container_task_id("grandchild") == "tui:sess-a"

    def test_alias_cycle_does_not_hang(self, monkeypatch):
        _enable_isolation(monkeypatch)
        terminal_tool.register_container_alias("x", "y")
        terminal_tool.register_container_alias("y", "x")
        # Any terminating answer is fine; the invariant is no infinite loop.
        assert terminal_tool._resolve_container_task_id("x") in {"x", "y"}


class TestRoutedScopeQualification:
    """A routed profile must qualify session-derived keys (#123989): one multiplexed process,
    two profiles, one colliding session id (header-less API fingerprint, shared DM chat id)
    → distinct sandboxes and cwd records. No routed home → historical raw key."""

    def test_colliding_session_id_is_isolated_per_routed_profile(self, monkeypatch, tmp_path):
        from agent import secret_scope
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        _enable_isolation(monkeypatch)
        raw = "api-9a5f7809eec0aac1"
        assert terminal_tool._resolve_container_task_id(raw) == raw  # CLI / standalone: unchanged
        homes = {}
        for name in ("research", "default"):
            homes[name] = tmp_path / "profiles" / name
            homes[name].mkdir(parents=True)
        secret_scope.set_multiplex_active(True)
        try:
            keys, cwds = {}, {}
            for name in ("research", "default", "research"):  # A → B → A
                token = set_hermes_home_override(str(homes[name]))
                try:
                    keys[name] = terminal_tool._resolve_container_task_id(raw)
                    terminal_tool.register_container_alias(f"child-{name}", raw)
                    assert terminal_tool._resolve_container_task_id(f"child-{name}") == keys[name]
                    if name not in cwds:
                        assert terminal_tool.get_session_cwd(raw) is None
                        terminal_tool.record_session_cwd(raw, f"/workspace/{name}")
                    cwds[name] = terminal_tool.get_session_cwd(raw)
                finally:
                    reset_hermes_home_override(token)
            assert keys["research"] == f"profile:research:{raw}"
            assert keys["default"] == f"default:{raw}"
            assert cwds == {"research": "/workspace/research", "default": "/workspace/default"}
            token = set_hermes_home_override(str(homes["default"]))
            try:
                terminal_tool.clear_session_cwd(raw)
            finally:
                reset_hermes_home_override(token)
            token = set_hermes_home_override(str(homes["research"]))
            try:
                assert terminal_tool.get_session_cwd(raw) == "/workspace/research"
            finally:
                reset_hermes_home_override(token)
        finally:
            secret_scope.set_multiplex_active(False)


class TestSessionScopedMountResolution:
    """_resolve_task_host_cwd: the single owner of the cwd→/workspace mount policy."""

    def _config(self, host_cwd="/Users/prev/dev/oldrepo", mount=True):
        return {
            "env_type": "docker",
            "docker_mount_cwd_to_workspace": mount,
            "host_cwd": host_cwd,
        }

    def test_shared_mode_keeps_legacy_host_cwd(self, monkeypatch):
        _disable_isolation(monkeypatch)
        cfg = self._config()
        assert (
            terminal_tool._resolve_task_host_cwd(cfg, "tui:sess-1")
            == "/Users/prev/dev/oldrepo"
        )

    def test_isolation_refuses_process_global_mount(self, monkeypatch, tmp_path):
        """The reported leak: a fresh session with NO attached workspace must
        not inherit the process-global TERMINAL_CWD-derived mount."""
        _enable_isolation(monkeypatch)
        cfg = self._config(host_cwd=str(tmp_path))
        assert terminal_tool._resolve_task_host_cwd(cfg, "tui:sess-new") is None

    def test_isolation_refuses_process_tagged_override(self, monkeypatch, tmp_path):
        """A cwd override tagged cwd_source='process' (gateway env-var fallback)
        is a launch artifact, not a session workspace — never a mount source."""
        _enable_isolation(monkeypatch)
        terminal_tool.register_task_env_overrides(
            "tui:sess-new", {"cwd": str(tmp_path), "cwd_source": "process"}
        )
        cfg = self._config(host_cwd=str(tmp_path))
        assert terminal_tool._resolve_task_host_cwd(cfg, "tui:sess-new") is None

    def test_isolation_mounts_session_attached_workspace(self, monkeypatch, tmp_path):
        """A workspace the user attached to THIS session does mount."""
        _enable_isolation(monkeypatch)
        ws = tmp_path / "attached"
        ws.mkdir()
        terminal_tool.register_task_env_overrides(
            "tui:sess-new", {"cwd": str(ws), "cwd_source": "session"}
        )
        cfg = self._config(host_cwd="/Users/prev/dev/oldrepo")
        assert terminal_tool._resolve_task_host_cwd(cfg, "tui:sess-new") == str(ws)

    def test_isolation_rejects_nonexistent_session_dir(self, monkeypatch, tmp_path):
        _enable_isolation(monkeypatch)
        terminal_tool.register_task_env_overrides(
            "tui:sess-new",
            {"cwd": str(tmp_path / "gone"), "cwd_source": "session"},
        )
        cfg = self._config()
        assert terminal_tool._resolve_task_host_cwd(cfg, "tui:sess-new") is None

    def test_isolation_rejects_in_container_path_as_mount(self, monkeypatch):
        _enable_isolation(monkeypatch)
        terminal_tool.register_task_env_overrides(
            "tui:sess-new", {"cwd": "/workspace", "cwd_source": "session"}
        )
        cfg = self._config()
        assert terminal_tool._resolve_task_host_cwd(cfg, "tui:sess-new") is None

    def test_mount_flag_off_means_no_mount(self, monkeypatch, tmp_path):
        _enable_isolation(monkeypatch)
        ws = tmp_path / "attached"
        ws.mkdir()
        terminal_tool.register_task_env_overrides(
            "tui:sess-new", {"cwd": str(ws), "cwd_source": "session"}
        )
        cfg = self._config(mount=False)
        assert terminal_tool._resolve_task_host_cwd(cfg, "tui:sess-new") is None

    def test_dispatcher_worker_mounts_its_workspace_when_profile_mount_is_off(self, monkeypatch, tmp_path):
        """A dispatcher-owned task mount wins over the shared profile default."""
        _enable_isolation(monkeypatch)
        workspace = tmp_path / "task-workspace"
        workspace.mkdir()
        monkeypatch.setenv("HERMES_KANBAN_TASK", "task-42")
        monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
        cfg = self._config(mount=False)

        assert terminal_tool._resolve_task_host_cwd(cfg, "worker-session") == str(workspace)

    def test_dispatcher_workspace_enables_the_docker_bind(self, monkeypatch, tmp_path):
        """The resolved worker workspace reaches Docker as an explicit bind request."""
        from terminal_backends import backends as terminal_tool_backends

        captured = {}

        class FakeDockerEnvironment:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        monkeypatch.setattr(terminal_tool_backends, "_DockerEnvironment", FakeDockerEnvironment)
        monkeypatch.setattr(terminal_tool, "_maybe_reap_docker_orphans", lambda _cc: None)

        terminal_tool_backends._build_docker_env(
            image="test-image", cwd="/workspace", timeout=30, task_id="worker-session",
            host_cwd=str(tmp_path), cc={"docker_mount_cwd_to_workspace": False},
        )

        assert captured["host_cwd"] == str(tmp_path)
        assert captured["auto_mount_cwd"] is True

    def _grant_env(self, monkeypatch, workspace):
        monkeypatch.setenv("HERMES_KANBAN_TASK", "task-42")
        monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))

    def test_kanban_grant_refuses_non_docker_unowned_and_invalid_paths(self, monkeypatch, tmp_path):
        """The grant is narrow: Docker only, an owned task, an existing absolute directory."""
        from agent.delegation_context import kanban_workspace_grant, non_dispatcher_owned_context

        workspace = tmp_path / "task-workspace"
        workspace.mkdir()
        self._grant_env(monkeypatch, workspace)
        assert kanban_workspace_grant({"env_type": "docker"}) == str(workspace)
        assert kanban_workspace_grant({"env_type": "local"}) is None
        for bad in ("", "relative/dir", str(tmp_path / "missing"), str(workspace / "file.txt")):
            monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", bad)
            assert kanban_workspace_grant({"env_type": "docker"}) is None, bad
        monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspace))
        monkeypatch.delenv("HERMES_KANBAN_TASK")
        assert kanban_workspace_grant({"env_type": "docker"}) is None

        # A cron run inside the worker inherits the env but is not working on the card.
        self._grant_env(monkeypatch, workspace)
        with non_dispatcher_owned_context():
            assert kanban_workspace_grant({"env_type": "docker"}) is None

    def test_child_that_runs_first_creates_the_container_with_the_card_mounted(self, monkeypatch, tmp_path):
        """A delegated child shares its parent's container; created without the bind, the parent
        would reuse it and lose the card's files."""
        from agent.delegation_context import delegated_child_context, owned_kanban_task

        self._grant_env(monkeypatch, tmp_path)
        cfg = self._config(mount=False)
        with delegated_child_context():
            assert owned_kanban_task() == "", "the mount must not hand the child the card itself"
            assert terminal_tool._resolve_task_host_cwd(cfg, "child-session") == str(tmp_path)
            assert terminal_tool._resolve_config_cwd("docker", False) == ("/workspace", str(tmp_path))
        assert terminal_tool._resolve_task_host_cwd(cfg, "worker-session") == str(tmp_path)

    def test_everything_inside_the_worker_keeps_guards_on_for_the_mounted_card(self, monkeypatch, tmp_path):
        """Children and cron runs can reach the parent's bound container, so approvals stay on."""
        from agent.delegation_context import delegated_child_context, non_dispatcher_owned_context

        self._grant_env(monkeypatch, tmp_path)
        cfg = self._config(mount=False)
        with delegated_child_context():
            assert terminal_tool._docker_has_host_access(cfg) is True
        with non_dispatcher_owned_context():
            assert terminal_tool._docker_has_host_access(cfg) is True

    def test_granted_workspace_beats_an_unrelated_configured_cwd(self, monkeypatch, tmp_path):
        """TERMINAL_CWD naming another project must not bind that project instead of the card."""
        card, other = tmp_path / "card", tmp_path / "other-project"
        card.mkdir()
        other.mkdir()
        self._grant_env(monkeypatch, card)
        monkeypatch.setenv("TERMINAL_CWD", str(other))
        for mount_flag in (False, True):
            assert terminal_tool._resolve_config_cwd("docker", mount_flag) == ("/workspace", str(card))

    def test_granted_workspace_keeps_dangerous_command_guards_on(self, monkeypatch, tmp_path):
        """A read-write host bind must never be treated as an empty sandbox."""
        self._grant_env(monkeypatch, tmp_path)
        assert terminal_tool._docker_has_host_access(self._config(mount=False)) is True

    def test_granted_workspace_starts_every_creation_path_in_workspace(self, monkeypatch, tmp_path):
        """config["cwd"] (lazy and execute_code creation) is /workspace, never the raw host path."""
        self._grant_env(monkeypatch, tmp_path)
        monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
        assert terminal_tool._resolve_config_cwd("docker", False) == ("/workspace", str(tmp_path))

    def test_granted_workspace_container_does_not_persist_in_shared_mode(self, monkeypatch, tmp_path):
        """Shared persistent mode: a per-card bind must not leave a long-lived container per card."""
        from terminal_backends import backends as terminal_tool_backends

        captured = {}

        class FakeDockerEnvironment:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        _disable_isolation(monkeypatch)
        self._grant_env(monkeypatch, tmp_path)
        monkeypatch.setattr(terminal_tool_backends, "_DockerEnvironment", FakeDockerEnvironment)
        monkeypatch.setattr(terminal_tool, "_maybe_reap_docker_orphans", lambda _cc: None)
        terminal_tool_backends._build_docker_env(
            image="test-image", cwd="/workspace", timeout=30, task_id="default",
            host_cwd=str(tmp_path), cc={"docker_mount_cwd_to_workspace": False},
        )
        assert captured["persist_across_processes"] is False

    def test_default_task_keeps_legacy_behavior_under_isolation(self, monkeypatch):
        """The single-session CLI parent ("default") keeps the legacy mount."""
        _enable_isolation(monkeypatch)
        cfg = self._config()
        assert (
            terminal_tool._resolve_task_host_cwd(cfg, None)
            == "/Users/prev/dev/oldrepo"
        )

    def test_non_docker_backend_never_mounts(self, monkeypatch):
        _disable_isolation(monkeypatch)
        cfg = self._config()
        cfg["env_type"] = "modal"
        assert terminal_tool._resolve_task_host_cwd(cfg, "t") is None


class TestRecordedHostCwdDiscardedOnContainers:
    """_resolve_command_cwd must not cd to a recorded HOST path in a sandbox.

    The reported exit-126 bug: the desktop gateway records the host launch
    dir as the session cwd; every subsequent command then ran
    ``cd /Users/<user>/dev/<repo> && <cmd>`` inside the container.
    """

    def test_host_record_discarded_for_docker(self):
        terminal_tool.record_session_cwd("sess-1", "/Users/me/dev/repo")
        cwd = terminal_tool._resolve_command_cwd(
            workdir=None, default_cwd="/workspace",
            session_key="sess-1", env_type="docker",
        )
        assert cwd == "/workspace"

    def test_container_record_honored_for_docker(self):
        """A legitimate in-container cd is the session's state — keep it."""
        terminal_tool.record_session_cwd("sess-1", "/workspace/subdir")
        cwd = terminal_tool._resolve_command_cwd(
            workdir=None, default_cwd="/workspace",
            session_key="sess-1", env_type="docker",
        )
        assert cwd == "/workspace/subdir"

    def test_host_record_kept_for_local_backend(self):
        terminal_tool.record_session_cwd("sess-1", "/home/me/project")
        cwd = terminal_tool._resolve_command_cwd(
            workdir=None, default_cwd="/anything",
            session_key="sess-1", env_type="local",
        )
        assert cwd == "/home/me/project"

    def test_explicit_workdir_still_wins(self):
        terminal_tool.record_session_cwd("sess-1", "/workspace/a")
        cwd = terminal_tool._resolve_command_cwd(
            workdir="/workspace/b", default_cwd="/workspace",
            session_key="sess-1", env_type="docker",
        )
        assert cwd == "/workspace/b"

    def test_no_env_type_keeps_previous_behavior(self):
        """Callers that don't pass env_type (legacy sites) are unchanged."""
        terminal_tool.record_session_cwd("sess-1", "/home/me/project")
        cwd = terminal_tool._resolve_command_cwd(
            workdir=None, default_cwd="/fallback", session_key="sess-1",
        )
        assert cwd == "/home/me/project"


class TestSessionScopedContainerLifecycle:
    def test_session_scoped_env_counts_persistent_for_turn_teardown(self, monkeypatch):
        """Session-scoped containers survive between turns (torn down at
        session close, not per-turn)."""
        _enable_isolation(monkeypatch)

        class _FakeEnv:
            _session_scoped = True
            _persistent = False

        monkeypatch.setitem(
            terminal_tool._active_environments, "tui:sess-1", _FakeEnv()
        )
        try:
            assert is_persistent_env("tui:sess-1") is True
        finally:
            terminal_tool._active_environments.pop("tui:sess-1", None)

    def test_create_environment_marks_session_scoped(self, monkeypatch):
        """_create_environment disables cross-process persist for session
        containers and stamps the marker the lifecycle paths read."""
        _enable_isolation(monkeypatch)
        captured = {}

        class _FakeDockerEnv:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        monkeypatch.setattr(terminal_tool_backends, "_DockerEnvironment", _FakeDockerEnv)
        monkeypatch.setattr(terminal_tool, "_maybe_reap_docker_orphans", lambda cc: None)

        env = terminal_tool_backends._create_environment(
            env_type="docker", image="img:1", cwd="/workspace", timeout=60,
            container_config={"docker_persist_across_processes": True},
            task_id="tui:sess-1",
        )
        assert captured["persist_across_processes"] is False
        assert env._session_scoped is True

    def test_create_environment_default_task_not_session_scoped(self, monkeypatch):
        _enable_isolation(monkeypatch)
        captured = {}

        class _FakeDockerEnv:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        monkeypatch.setattr(terminal_tool_backends, "_DockerEnvironment", _FakeDockerEnv)
        monkeypatch.setattr(terminal_tool, "_maybe_reap_docker_orphans", lambda cc: None)

        env = terminal_tool_backends._create_environment(
            env_type="docker", image="img:1", cwd="/workspace", timeout=60,
            container_config={"docker_persist_across_processes": True},
            task_id="default",
        )
        assert captured["persist_across_processes"] is True
        assert getattr(env, "_session_scoped", False) is False
