"""Docker MEDIA delivery after the terminal refused to bind the launch cwd at ``/workspace``.

With ``docker_mount_cwd_to_workspace`` on, a cwd that is or contains a home or a Hermes home is not
bound (``terminal_backends.docker_mount_guard``); the container's ``/workspace`` is then its own
sandbox directory. Delivery has to look there, and must never treat the refused host directory as
the host side of ``/workspace``: that would hand out host files the container never had.
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.platforms.base import BasePlatformAdapter, _translate_docker_container_media_path
from gateway.platforms.docker_media_paths import _docker_sandbox_dir_candidates
from gateway.run_turn_runner import run_turn_stream_consumer
from gateway.session_context import scoped_current_session_id, scoped_session_key
from gateway.session_policy import bind_turn_workspace, unbind_turn_workspace
from gateway.stream_consumer import GatewayStreamConsumer
from gateway.turn_context import TurnContext
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from terminal_backends.terminal_scope import bind_terminal_task, bound_terminal_task
from tests.gateway.test_drain_generation_fence import _setup, _stub_turn
from tools.connectors.gateway.errors import ToolGatewayError
from tools.connectors.gateway.file_paths import location
from tools.terminal_tool import (
    clear_task_env_overrides, register_container_alias, register_task_env_overrides, workspace_key_for,
)


@pytest.fixture
def docker_media(tmp_path, monkeypatch):
    """Persistent Docker with cwd mounting on, a fake user home holding the Hermes home, and the
    profile sandbox's ``/workspace`` holding one container-made file. Marker files only."""
    home = tmp_path / "home"
    hermes_home = home / ".hermes"
    project = home / "projects" / "app"
    sandbox = tmp_path / "sandboxes"
    for path in (hermes_home / "memories", project, home / "notes"):
        path.mkdir(parents=True)
    (home / "notes" / "marker.txt").write_text("host-only marker\n")
    (hermes_home / "memories" / "marker.txt").write_text("host-only marker\n")
    (project / "report.txt").write_text("project file\n")
    workspace = sandbox / "docker" / "default" / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "out.txt").write_text("made in the container\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("HERMES_REAL_HOME", raising=False)
    # The guard also protects the OS account's root, read from the password database, not HOME.
    monkeypatch.setattr("hermes_constants._account_home", lambda: home)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "true")
    monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true")
    monkeypatch.setenv("TERMINAL_SANDBOX_DIR", str(sandbox))
    monkeypatch.delenv("TERMINAL_DOCKER_VOLUMES", raising=False)
    monkeypatch.delenv("TERMINAL_DOCKER_SHARED_CONTAINER_KEY", raising=False)
    return {"home": home, "hermes_home": hermes_home, "project": project, "sandbox": sandbox,
            "workspace": workspace}


def _deliver(path):
    return BasePlatformAdapter.validate_media_delivery_path(path)


@pytest.mark.parametrize("launch", ["home", "hermes_home"])
def test_a_refused_launch_dir_delivers_from_the_sandbox_workspace(docker_media, monkeypatch, launch):
    monkeypatch.setenv("TERMINAL_CWD", str(docker_media[launch]))

    assert _deliver("/workspace/out.txt") == str((docker_media["workspace"] / "out.txt").resolve())


@pytest.mark.parametrize("launch,named", [
    ("home", "/workspace/notes/marker.txt"),
    ("home", "/workspace/.hermes/memories/marker.txt"),
    ("hermes_home", "/workspace/memories/marker.txt"),
])
def test_a_refused_launch_dir_is_never_the_host_side_of_workspace(docker_media, monkeypatch, launch, named):
    """The container never had these host files; a /workspace path must not reach them."""
    monkeypatch.setenv("TERMINAL_CWD", str(docker_media[launch]))

    assert _deliver(named) is None


@pytest.mark.parametrize("launch", ["profiles/work", "logs", "../../srv/work-home"])
def test_a_launch_dir_linked_out_of_the_hermes_home_is_never_the_host_side_of_workspace(
        docker_media, monkeypatch, launch):
    """A sibling profile or a state dir linked outside the Hermes home is refused like the terminal
    refuses it, by its link and by its real directory."""
    srv = docker_media["home"].parent / "srv"
    for name in ("work-home", "log-store"):
        (srv / name).mkdir(parents=True)
        (srv / name / "marker.txt").write_text("host-only marker\n")
    (docker_media["hermes_home"] / "profiles").mkdir()
    (docker_media["hermes_home"] / "profiles" / "work").symlink_to(srv / "work-home", target_is_directory=True)
    (docker_media["hermes_home"] / "logs").symlink_to(srv / "log-store", target_is_directory=True)
    monkeypatch.setenv("TERMINAL_CWD", str(docker_media["hermes_home"] / launch))

    assert _deliver("/workspace/marker.txt") is None


def test_an_ordinary_project_launch_dir_is_still_the_workspace_root(docker_media, monkeypatch):
    monkeypatch.setenv("TERMINAL_CWD", str(docker_media["project"]))

    assert _deliver("/workspace/report.txt") == str((docker_media["project"] / "report.txt").resolve())


def test_an_explicit_workspace_volume_keeps_its_own_root(docker_media, monkeypatch):
    """docker_volumes is the user's own mapping; the terminal binds it as given."""
    monkeypatch.setenv("TERMINAL_CWD", str(docker_media["home"]))
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{docker_media['home']}:/workspace"]))

    assert _deliver("/workspace/notes/marker.txt") == str((docker_media["home"] / "notes" / "marker.txt").resolve())


def _session_sandbox(docker_media, key):
    workspace = docker_media["sandbox"] / "docker" / _docker_sandbox_dir_candidates("", key)[0] / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "out.txt").write_text("made in the session container\n")
    return workspace


@pytest.mark.parametrize("bound", ["home", "hermes_home"])
def test_session_lookup_for_a_refused_workspace_uses_its_sandbox_only(docker_media, monkeypatch, bound):
    """The session-keyed lookup (web file routes): the session's own sandbox, never the refused dir."""
    cwd = str(docker_media[bound])
    monkeypatch.setenv("TERMINAL_CWD", cwd)
    key = workspace_key_for(cwd)
    own = _session_sandbox(docker_media, key)

    def translate(path):
        return _translate_docker_container_media_path(Path(path), workspace_key=key, workspace_cwd=cwd, quiet=True)

    assert translate("/workspace/out.txt") == (own / "out.txt").resolve()
    named = "/workspace/notes/marker.txt" if bound == "home" else "/workspace/memories/marker.txt"
    assert translate(named) is None


@pytest.mark.parametrize("routed", [False, True])
def test_a_turn_that_bound_a_refused_workspace_delivers_from_its_own_container(docker_media, monkeypatch, routed):
    """A local (Desktop/CLI-gateway) turn launched from the home binds its workspace, so its container
    is ``default:ws:<digest>`` and /workspace is that container's sandbox. In-turn checks with no digest
    (a connector file input) must not hand out the profile container's same-named file instead."""
    home = str(docker_media["home"])
    monkeypatch.setenv("TERMINAL_CWD", home)
    policy = SimpleNamespace(cwd=home, terminal_json=json.dumps(
        {"TERMINAL_ENV": "docker", "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE": "true"}))
    session_id = "desktop-turn"
    monkeypatch.setenv("HERMES_SESSION_ID", session_id)  # a process value is not a turn binding
    if routed:
        other = docker_media["hermes_home"] / "profiles" / "work"
        other.mkdir(parents=True)
        bind_turn_workspace(SimpleNamespace(cwd=str(docker_media["project"]), terminal_json=policy.terminal_json),
                            session_id)
    token = set_hermes_home_override(other) if routed else None
    try:
        profile = _session_sandbox(docker_media, "") if routed else docker_media["workspace"]
        own = _session_sandbox(docker_media, workspace_key_for(home))
        bind_turn_workspace(policy, session_id)
        with scoped_current_session_id(session_id), scoped_session_key("agent:main"), bind_terminal_task(session_id):
            assert location("/workspace/out.txt", session_id, writing=False).host == (own / "out.txt").resolve()
        assert _deliver("/workspace/out.txt") == str((profile / "out.txt").resolve())
    finally:
        unbind_turn_workspace(session_id)
        if token is not None:
            reset_hermes_home_override(token)
            unbind_turn_workspace(session_id)


@pytest.mark.parametrize("surface", ["child", "tui-distinct-id", "tui-same-id"])
def test_connector_uses_the_terminal_workspace_of_the_current_task(docker_media, monkeypatch, surface):
    cwd = str(docker_media["home"])
    monkeypatch.setenv("TERMINAL_CWD", cwd)
    own = _session_sandbox(docker_media, workspace_key_for(cwd)) / "out.txt"
    task_id = "tool-task"
    session_id = task_id if surface == "tui-same-id" else "durable-session"
    session_key = "parent-route" if surface == "child" else task_id
    owner = "parent-task" if surface == "child" else task_id
    register_task_env_overrides(owner, {"cwd": cwd, "cwd_source": "session"})
    if surface == "child":
        register_container_alias(task_id, owner)
    try:
        with scoped_current_session_id(session_id), scoped_session_key(session_key):
            with bind_terminal_task(task_id):
                assert _deliver("/workspace/out.txt") == str(own.resolve())
                assert location("/workspace/out.txt", task_id, writing=False).host == own.resolve()
                own.with_name("README").touch()
                assert GatewayStreamConsumer._display_text("Here\nMEDIA:/workspace/README") == "Here"
            assert _deliver("/workspace/out.txt") == str(docker_media["workspace"] / "out.txt")
    finally:
        clear_task_env_overrides(task_id)
        clear_task_env_overrides(owner)


def test_a_turn_on_a_project_workspace_uses_the_project(docker_media, monkeypatch):
    """The common in-turn case: the task's own project folder is bound at /workspace, whatever the
    profile cwd is."""
    monkeypatch.setenv("TERMINAL_CWD", str(docker_media["home"]))
    task_id = "project-task"
    register_task_env_overrides(task_id, {"cwd": str(docker_media["project"]), "cwd_source": "session"})
    try:
        with scoped_session_key(task_id), bind_terminal_task(task_id):
            assert location("/workspace/report.txt", task_id, writing=False).host == (
                docker_media["project"] / "report.txt").resolve()
    finally:
        clear_task_env_overrides(task_id)


@pytest.mark.parametrize("bound", [False, True])
def test_an_unusable_sandbox_root_is_a_miss_not_an_error(docker_media, monkeypatch, tmp_path, bound):
    """Path translation fails closed: a sandbox root that cannot be created is no /workspace root,
    so an ordinary host file still delivers, inside a turn as outside one."""
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("")
    monkeypatch.setenv("TERMINAL_SANDBOX_DIR", str(blocker / "sandboxes"))
    monkeypatch.setenv("TERMINAL_CWD", str(docker_media["home"]))
    host_file = tmp_path / "chart.png"
    host_file.write_bytes(b"png")
    with scoped_session_key("sandbox-task"), bind_terminal_task("sandbox-task" if bound else None):
        assert _deliver(str(host_file)) == str(host_file.resolve())


@pytest.mark.asyncio
async def test_gateway_stream_uses_the_turn_workspace(docker_media, monkeypatch):
    cwd = str(docker_media["home"])
    monkeypatch.setenv("TERMINAL_CWD", cwd)
    own = _session_sandbox(docker_media, workspace_key_for(cwd))
    (own / "README").touch()
    task_id = "stream-task"
    register_task_env_overrides(task_id, {"cwd": cwd, "cwd_source": "session"})

    async def consume():
        assert GatewayStreamConsumer._display_text("Here\nMEDIA:/workspace/README") == "Here"

    try:
        with scoped_session_key("stream-route"):
            await run_turn_stream_consumer([SimpleNamespace(run=consume)], task_id)
            assert GatewayStreamConsumer._display_text("Here\nMEDIA:/workspace/README") != "Here"
    finally:
        clear_task_env_overrides(task_id)


@pytest.mark.asyncio
async def test_spawned_gateway_stream_binds_the_turn_task(monkeypatch):
    runner, _, source, key = _setup()
    task_id = "stream-terminal-task"
    result = {"final_response": "done", "messages": []}
    seen_task = asyncio.get_running_loop().create_future()

    async def consume():
        seen_task.set_result(bound_terminal_task())

    ctx = TurnContext(source=source, session_key=key, session_id=task_id,
                      result_holder=[result], stream_consumer_holder=[SimpleNamespace(run=consume)],
                      mute_notification_reply=True)
    _stub_turn(runner, monkeypatch, ctx, result)

    async def await_worker(*args):
        await asyncio.wait_for(asyncio.shield(seen_task), timeout=5)
        return result

    monkeypatch.setattr(runner, "_run_agent_await_turn_worker", await_worker)
    await runner._run_agent_inner("hello", "", [], source, task_id, session_key=key)

    assert seen_task.result() == task_id
    assert bound_terminal_task() is None


def test_connector_cannot_select_another_tasks_workspace(docker_media, monkeypatch):
    home = str(docker_media["home"])
    hermes_home = str(docker_media["hermes_home"])
    monkeypatch.setenv("TERMINAL_CWD", home)
    _session_sandbox(docker_media, workspace_key_for(hermes_home))
    register_task_env_overrides("foreign", {"cwd": hermes_home, "cwd_source": "session"})
    try:
        with scoped_current_session_id("foreign"), scoped_session_key("current-route"):
            with bind_terminal_task("current"):
                assert _deliver("/workspace/out.txt") == str(docker_media["workspace"] / "out.txt")
                with pytest.raises(ToolGatewayError) as refused:
                    location("/workspace/out.txt", "foreign", writing=False)
                assert refused.value.code == "FILE_NOT_ALLOWED"
            assert location("/workspace/out.txt", "foreign", writing=False).host == docker_media["workspace"] / "out.txt"
    finally:
        clear_task_env_overrides("foreign")


def test_a_refused_shared_container_miss_does_not_fall_through_to_the_profile_sandbox(docker_media, monkeypatch):
    """With a shared container key, /workspace is the shared sandbox; the profile sandbox's
    same-named file is another container's."""
    monkeypatch.setenv("TERMINAL_CWD", str(docker_media["home"]))
    monkeypatch.setenv("TERMINAL_DOCKER_SHARED_CONTAINER_KEY", "team")
    shared = docker_media["sandbox"] / "docker" / _docker_sandbox_dir_candidates()[0] / "workspace"
    shared.mkdir(parents=True)
    (shared / "made.txt").write_text("made in the shared container\n")

    assert _deliver("/workspace/made.txt") == str((shared / "made.txt").resolve())
    assert _deliver("/workspace/out.txt") is None


def test_session_lookup_for_a_project_workspace_uses_the_project(docker_media, monkeypatch):
    cwd = str(docker_media["project"])
    monkeypatch.setenv("TERMINAL_CWD", cwd)
    key = workspace_key_for(cwd)

    translated = _translate_docker_container_media_path(
        Path("/workspace/report.txt"), workspace_key=key, workspace_cwd=cwd, quiet=True)

    assert translated == (docker_media["project"] / "report.txt").resolve()


def test_a_shared_container_never_guesses_a_refused_launch_dir(docker_media, monkeypatch):
    """With a shared container key the profile cwd is only a guess at /workspace's host side; a
    refused one is not used, so the shared sandbox answers instead."""
    monkeypatch.setenv("TERMINAL_CWD", str(docker_media["home"]))
    monkeypatch.setenv("TERMINAL_DOCKER_SHARED_CONTAINER_KEY", "team")
    key = workspace_key_for(str(docker_media["project"]))
    shared = _session_sandbox(docker_media, key)

    def translate(path):
        return _translate_docker_container_media_path(Path(path), workspace_key=key, quiet=True)

    assert translate("/workspace/out.txt") == (shared / "out.txt").resolve()
    assert translate("/workspace/notes/marker.txt") is None


@pytest.mark.parametrize("launch,mount_cwd", [("home", "true"), ("project", "true"), ("project", "false")])
def test_a_named_volume_at_workspace_leaves_no_host_root(docker_media, monkeypatch, launch, mount_cwd):
    """A named volume owns /workspace (the terminal binds nothing there): the stale profile sandbox
    copy and the launch dir are both other directories than the container's /workspace."""
    monkeypatch.setenv("TERMINAL_CWD", str(docker_media[launch]))
    monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", mount_cwd)
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps(["review-cache:/workspace"]))
    (docker_media["project"] / "out.txt").write_text("project copy\n")

    assert _deliver("/workspace/out.txt") is None


def test_a_named_volume_elsewhere_does_not_block_the_sandbox(docker_media, monkeypatch):
    monkeypatch.setenv("TERMINAL_CWD", str(docker_media["home"]))
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps(["review-cache:/workspace-cache"]))

    assert _deliver("/workspace/out.txt") == str((docker_media["workspace"] / "out.txt").resolve())


def test_a_refused_launch_dir_does_not_reach_a_legacy_session_sandbox(docker_media, monkeypatch):
    """With a session key but no workspace digest, the refused container is the profile container;
    the older per-session sandbox layout is not its /workspace."""
    monkeypatch.setenv("TERMINAL_CWD", str(docker_media["home"]))
    legacy = docker_media["sandbox"] / "docker" / _docker_sandbox_dir_candidates("review-session")[-1] / "workspace"
    legacy.mkdir(parents=True)
    (legacy / "old.txt").write_text("legacy session copy\n")

    def translate(path):
        return _translate_docker_container_media_path(Path(path), session_key="review-session", quiet=True)

    assert translate("/workspace/old.txt") is None
    assert translate("/workspace/out.txt") == (docker_media["workspace"] / "out.txt").resolve()
