"""Which host directory the Docker backend binds as the container's working directory.

Drives the real ``DockerEnvironment`` constructor with ``subprocess.run`` faked (no daemon) and reads
the ``-v`` specs of the ``docker run`` argv it produced.
"""
import logging
import subprocess

import pytest

from hermes_constants import pin_process_hermes_home, reset_hermes_home_override, set_hermes_home_override
from terminal_backends import docker as docker_env
from tools import terminal_tool
from tools.terminal_tool_result import finalize_foreground_result


@pytest.fixture
def docker_run_argv(monkeypatch):
    """Construct a DockerEnvironment; return it with the argv of its ``docker run``."""
    docker_env._cgroup_limits_ok = True
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = []

    def _run(cmd, **kwargs):
        calls.append(list(cmd) if isinstance(cmd, list) else cmd)
        stdout = "fresh-container\n" if isinstance(cmd, list) and cmd[1:2] == ["run"] else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(docker_env.subprocess, "run", _run)

    def build(host_cwd, *, volumes=None, persistent=False, cwd="/workspace"):
        calls.clear()
        env = docker_env.DockerEnvironment(
            image="python:3.11", cwd=cwd, task_id="mount-guard", volumes=volumes or [],
            host_cwd=str(host_cwd), auto_mount_cwd=True, persistent_filesystem=persistent,
            persist_across_processes=False)
        return env, next(c for c in calls if isinstance(c, list) and c[1:2] == ["run"])

    return build


def _binds(argv):
    return [argv[i + 1] for i, arg in enumerate(argv) if arg == "-v"]


def _workspace_sources(argv):
    return [spec.rsplit(":/workspace", 1)[0] for spec in _binds(argv) if spec.endswith(":/workspace")]


def _point_home(monkeypatch, home):
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("HERMES_REAL_HOME", raising=False)
    # The guard also protects the OS account's root, read from the password database, not HOME.
    monkeypatch.setattr("hermes_constants._account_home", lambda: home)


@pytest.fixture
def layout(tmp_path, monkeypatch):
    """A fake user home holding the Hermes root, with the active profile under it."""
    home = tmp_path / "home"
    root = home / ".hermes"
    profile = root / "profiles" / "work"
    project = home / "projects" / "app"
    for path in (profile, project):
        path.mkdir(parents=True)
    _point_home(monkeypatch, home)
    monkeypatch.setenv("HERMES_HOME", str(profile))
    return {"home": home, "root": root, "profile": profile, "project": project, "tmp": tmp_path}


@pytest.mark.parametrize("which", ["home", "root", "profile", "tmp"])
def test_home_and_hermes_dirs_are_not_bound_into_the_container(docker_run_argv, layout, which, caplog):
    caplog.set_level(logging.WARNING, logger=docker_env.__name__)

    env, argv = docker_run_argv(layout[which])

    assert not any(spec.startswith(f"{layout[which]}:") for spec in _binds(argv))
    assert env.host_cwd is None and env.host_cwd_mount is None
    # The sandbox keeps its own /workspace and the container starts there.
    assert "--tmpfs" in argv and "/workspace:rw,exec,size=10g" in argv
    assert argv[argv.index("-w") + 1] == "/workspace"
    assert "project directory" in caplog.text and str(layout[which]) in caplog.text


@pytest.mark.parametrize("below", [
    "profiles", "profiles/other", "profiles/other/sessions", "profiles/work/sessions", "profiles/work/memories",
    "kanban", "kanban/boards/review", "kanban/attachments", "kanban/boards/review/logs", "sandboxes",
    "profiles/work/sandboxes/docker/t/home",
    "hermes-agent"])  # the install checkout: a dashboard-started gateway's cwd, and code the host runs
def test_hermes_state_below_the_hermes_root_is_not_bound(docker_run_argv, layout, below):
    source = layout["root"] / below
    source.mkdir(parents=True, exist_ok=True)

    env, argv = docker_run_argv(source)

    assert _workspace_sources(argv) == [] and env.host_cwd is None


@pytest.mark.parametrize("below", [
    "kanban/workspaces/t1", "kanban/boards/review/workspaces/t1",
    "profiles/work/kanban/workspaces/t1", "profiles/work/workspace", "profiles/other/sandboxes/docker/t/workspace"])
def test_work_trees_hermes_keeps_below_its_home_are_still_bound(docker_run_argv, layout, below):
    source = layout["root"] / below
    source.mkdir(parents=True, exist_ok=True)

    _, argv = docker_run_argv(source)

    assert _workspace_sources(argv) == [str(source)]


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("typed", [
    "WORKSPACE/app", "Workspace/app", "Profiles/work/Workspace/app", "Kanban/Workspaces/t1"])
def test_a_work_tree_typed_in_another_case_is_still_a_work_tree_on_windows(layout, typed):
    """Windows names match in any case: a hand-typed spelling of a work tree is judged like the real one."""
    from terminal_backends.docker_mount_guard import host_cwd_mount_refusal

    (layout["root"] / typed.lower()).mkdir(parents=True, exist_ok=True)

    assert host_cwd_mount_refusal(str(layout["root"] / typed)) is None
    assert host_cwd_mount_refusal(str(layout["root"] / "MEMORIES")) is not None


def test_the_user_home_is_refused_when_hermes_lives_elsewhere(docker_run_argv, tmp_path, monkeypatch):
    """A service-style install: HERMES_HOME outside the user's home still never binds the home."""
    home, service = tmp_path / "home", tmp_path / "srv" / "hermes"
    (home / "code").mkdir(parents=True)
    service.mkdir(parents=True)
    _point_home(monkeypatch, home)
    monkeypatch.setenv("HERMES_REAL_HOME", str(tmp_path))  # the account home differs from HOME here
    monkeypatch.setenv("HERMES_HOME", str(service))

    assert _workspace_sources(docker_run_argv(home)[1]) == []
    assert _workspace_sources(docker_run_argv(home / "code")[1]) == [str(home / "code")]


def test_the_account_home_is_refused_when_home_is_repointed(docker_run_argv, layout, monkeypatch):
    account = layout["tmp"] / "account"
    account.mkdir()
    monkeypatch.setenv("HERMES_REAL_HOME", str(account))

    env, argv = docker_run_argv(account)

    assert _workspace_sources(argv) == [] and env.host_cwd is None


def test_the_launch_root_is_refused_while_serving_a_routed_profile(docker_run_argv, layout):
    """A multiplexed process serving a profile outside the launch root protects both roots."""
    routed = layout["tmp"] / "srv" / "hermes" / "profiles" / "ops"
    routed.mkdir(parents=True)
    token = set_hermes_home_override(routed)
    try:
        launch_root = docker_run_argv(layout["root"])[1]
        routed_root = docker_run_argv(routed.parent.parent)[1]
    finally:
        reset_hermes_home_override(token)

    assert _workspace_sources(launch_root) == []
    assert _workspace_sources(routed_root) == []


def test_a_sibling_of_a_pinned_launch_profile_is_refused(docker_run_argv, tmp_path, monkeypatch):
    """An embedding host (Hermes WebUI) pins its launch profile and mirrors the served one into
    HERMES_HOME: the pinned profile's root, with its sibling profiles, stays protected."""
    home, launch_root, routed_root = tmp_path / "home", tmp_path / "opt" / "hermes", tmp_path / "srv" / "hermes"
    launch, sibling = launch_root / "profiles" / "main", launch_root / "profiles" / "other"
    routed = routed_root / "profiles" / "ops"
    for path in (home, launch, sibling, routed):
        path.mkdir(parents=True)
    for root in (launch_root, routed_root):
        (root / "config.yaml").write_text("{}\n")
    _point_home(monkeypatch, home)
    monkeypatch.setenv("HERMES_HOME", str(routed))  # the host's mirror of the served profile
    pin_process_hermes_home(launch)
    token = set_hermes_home_override(routed)
    try:
        env, argv = docker_run_argv(sibling)
    finally:
        reset_hermes_home_override(token)
        pin_process_hermes_home(None)

    assert _workspace_sources(argv) == [] and env.host_cwd is None


@pytest.fixture
def linked_profile(tmp_path, monkeypatch):
    """A default-profile session (HERMES_HOME is the root) whose sibling profile ``profiles/work`` and
    whose ``memories`` are links to directories outside the root. Marker files only."""
    home, root, srv = tmp_path / "home", tmp_path / "home" / ".hermes", tmp_path / "srv"
    for path in (root / "profiles", srv / "work-home" / "workspace", srv / "memory-store", srv / "other"):
        path.mkdir(parents=True)
    (srv / "work-home" / "config.yaml").write_text("marker: true\n")
    (root / "profiles" / "work").symlink_to(srv / "work-home", target_is_directory=True)
    (root / "memories").symlink_to(srv / "memory-store", target_is_directory=True)
    _point_home(monkeypatch, home)
    monkeypatch.setenv("HERMES_HOME", str(root))
    return {"root": root, "srv": srv}


@pytest.mark.parametrize("spelled,bound", [
    ("{root}/profiles/work", False),  # the sibling profile, through its link
    ("{srv}/work-home", False),  # the same profile, by its real directory
    ("{root}/memories", False),  # state below the root, linked out of it
    ("{root}/profiles/work/workspace", True),  # the linked profile's work tree
    ("{srv}/work-home/workspace", True),
    ("{srv}/other", True),  # unrelated, next to the link target
])
def test_a_profile_linked_outside_the_root_is_still_a_profile_home(docker_run_argv, linked_profile, spelled, bound):
    source = spelled.format(**linked_profile)

    env, argv = docker_run_argv(source)

    assert _workspace_sources(argv) == ([source] if bound else [])
    assert (env.host_cwd == source) is bound


def test_symlink_to_the_home_is_not_bound(docker_run_argv, layout):
    link = layout["tmp"] / "link-to-home"
    link.symlink_to(layout["home"], target_is_directory=True)

    env, argv = docker_run_argv(link)

    assert _workspace_sources(argv) == [] and env.host_cwd is None


def test_persistent_sandbox_workspace_replaces_a_refused_bind(docker_run_argv, layout):
    env, argv = docker_run_argv(layout["home"], persistent=True)

    assert _workspace_sources(argv) == [env._workspace_dir]


def test_project_directory_under_the_home_is_still_bound(docker_run_argv, layout):
    env, argv = docker_run_argv(layout["project"])

    assert f"{layout['project']}:/workspace" in _binds(argv)
    assert (env.host_cwd, env.host_cwd_mount) == (str(layout["project"]), "/workspace")


def test_a_home_the_user_mounted_through_docker_volumes_keeps_its_mapping(docker_run_argv, layout, caplog):
    caplog.set_level(logging.WARNING, logger=docker_env.__name__)

    env, argv = docker_run_argv(layout["home"], volumes=[f"{layout['home']}:/host-home"])

    assert _binds(argv).count(f"{layout['home']}:/host-home") == 1
    assert (env.host_cwd, env.host_cwd_mount) == (str(layout["home"]), "/host-home")
    assert "Not mounting" not in caplog.text


@pytest.mark.parametrize("which,expected", [("home", "{src}/child"), ("project", "/workspace/child")])
def test_workdir_after_a_refused_bind(docker_run_argv, layout, which, expected):
    """The inherited cwd lands in /workspace either way. An explicit workdir is translated only
    through a real bind: under a refused source it is passed through unchanged as a container path."""
    source = str(layout[which])
    env, _ = docker_run_argv(source)
    terminal_tool.record_session_cwd("mount-guard-session", source)

    def resolve(workdir):
        return terminal_tool._resolve_command_cwd(
            workdir=workdir, default_cwd="/workspace", session_key="mount-guard-session",
            env_type="docker", mounted_host=env.host_cwd or source, env=env)

    try:
        assert resolve(None) == "/workspace"
        assert resolve(f"{source}/child") == expected.format(src=source)
    finally:
        terminal_tool.clear_session_cwd("mount-guard-session")


@pytest.fixture
def live_env_registry(monkeypatch):
    """Empty terminal-tool session state, so a test can cache one live env and re-register its cwd."""
    for name in ("_session_cwd", "_task_env_overrides", "_active_environments", "_container_aliases"):
        monkeypatch.setattr(terminal_tool, name, {})
    return terminal_tool._active_environments


@pytest.fixture
def service(tmp_path, monkeypatch):
    """A service-style HERMES_HOME (``<tmp>/srv/hermes``): outside the user home and matching none of
    the /home, /Users or drive prefixes, so only the refusal marks it as a host path."""
    home, service = tmp_path / "home", tmp_path / "srv" / "hermes"
    for path in (home, service / "sessions", service / "workspace" / "app", service.with_name("hermes2")):
        path.mkdir(parents=True)
    service.with_name("alias").symlink_to(service, target_is_directory=True)
    _point_home(monkeypatch, home)
    monkeypatch.setenv("HERMES_HOME", str(service))
    return service


@pytest.mark.parametrize("registered", ["{home}", "{home}/sessions", "{home}/workspace/app"])
def test_a_refused_host_cwd_never_becomes_the_live_container_cwd(
        docker_run_argv, live_env_registry, service, registered):
    """Re-registering the refused dir (or a path under it) after the bind was refused must keep the
    container's own cwd: nothing of that host directory is mounted, so every file-tools ``cd`` would fail."""
    env, argv = docker_run_argv(service)
    env.env_type = "docker"  # the tag terminal_backends.backends._create_environment sets
    live_env_registry["default"] = env  # a cwd-only override resolves to the "default" container
    assert not any(spec.startswith(f"{service}:") for spec in _binds(argv))

    terminal_tool.register_task_env_overrides("svc-session", {"cwd": registered.format(home=service)})

    assert env.cwd == "/workspace"
    assert terminal_tool.get_session_cwd("svc-session") == registered.format(home=service)
    # The per-command path reads the session record (still the host path); it must not cd there.
    assert terminal_tool._resolve_command_cwd(
        workdir=None, default_cwd=env.cwd, session_key="svc-session", env_type="docker",
        mounted_host=env.host_cwd or str(service), env=env) == "/workspace"


def test_an_unrelated_absolute_cwd_still_reaches_the_live_env(docker_run_argv, live_env_registry, layout):
    """Only the refused directory is held back; other container paths are applied as before."""
    env, _ = docker_run_argv(layout["home"])
    env.env_type = "docker"
    live_env_registry["default"] = env

    terminal_tool.register_task_env_overrides("svc-session", {"cwd": "/opt/project"})

    assert env.cwd == "/opt/project"


@pytest.mark.parametrize("start", ["{home}", "{home}/sessions", "{alias}/sessions"])
def test_construction_under_a_refused_dir_starts_in_the_containers_workspace(docker_run_argv, service, start):
    """No bind exists, so a requested cwd at or under the refused dir is never passed as ``-w``."""
    cwd = start.format(home=service, alias=service.with_name("alias"))

    env, argv = docker_run_argv(service, cwd=cwd)

    assert argv[argv.index("-w") + 1] == "/workspace" and env.cwd == "/workspace"


def test_construction_keeps_a_container_cwd_outside_the_refused_dir(docker_run_argv, service):
    env, argv = docker_run_argv(service, cwd="/opt/app")

    assert argv[argv.index("-w") + 1] == "/opt/app" and env.cwd == "/opt/app"


def test_file_tools_first_touch_with_a_recorded_child_of_the_refused_dir(
        docker_run_argv, live_env_registry, service, monkeypatch):
    """A file tool that creates the env before any command reads the session record (a host path
    under the refused dir) and must not start the container there."""
    from tools.builtin.files import tool as file_tools

    plan = {"cwd": "/workspace", "host_cwd": str(service), "env_type": "docker",
            "docker_mount_cwd_to_workspace": True, "timeout": 180}
    monkeypatch.setattr(terminal_tool, "_get_env_config", lambda: plan)
    monkeypatch.setattr(terminal_tool, "_select_image", lambda *a: "python:3.11")
    terminal_tool.record_session_cwd("file-session", str(service / "sessions"))
    calls = []
    real_run = docker_env.subprocess.run
    monkeypatch.setattr(docker_env.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or real_run(cmd, **kw))

    _, env = file_tools._create_terminal_env_for_file_ops("file-session", "default")

    argv = next(c for c in calls if isinstance(c, list) and c[1:2] == ["run"])
    assert argv[argv.index("-w") + 1] == "/workspace" and env.cwd == "/workspace"
    assert env.host_cwd is None


@pytest.mark.parametrize("recorded", [None, "{home}/sessions"])
def test_a_plan_default_under_the_refused_dir_falls_back_to_workspace(docker_run_argv, live_env_registry, service,
                                                                     recorded):
    """Foreground and background commands share this resolver; with the plan default itself under the
    refused dir, neither the default nor a dropped record may hand back a host path."""
    env, _ = docker_run_argv(service)
    if recorded:
        terminal_tool.record_session_cwd("svc-session", recorded.format(home=service))

    assert terminal_tool._resolve_command_cwd(
        workdir=None, default_cwd=str(service / "sessions"), session_key="svc-session", env_type="docker",
        mounted_host=str(service), env=env) == "/workspace"


def test_a_cwd_the_container_reported_under_the_refused_spelling_is_kept(docker_run_argv, live_env_registry, layout):
    """Root launched from /root refuses /root, yet the sandbox has its own /root. A cwd the container
    reported after a ``cd`` (env.cwd follows it) is a container path, so the session keeps it."""
    env, _ = docker_run_argv(layout["home"])
    reported = f"{layout['home']}/proj"
    result = {"output": f"{env._cwd_marker}{reported}{env._cwd_marker}\n", "returncode": 0}
    env._update_cwd(result)
    finalize_foreground_result(
        command="cd proj", result=result, env=env, env_type="docker", effective_task_id="svc-session",
        task_id="svc-session", session_id="svc-session", session_key="svc-session",
        workdir=None, command_cwd="/workspace", approval_note=None,
    )

    assert terminal_tool._resolve_command_cwd(
        workdir=None, default_cwd="/workspace", session_key="svc-session", env_type="docker",
        mounted_host=str(layout["home"]), env=env) == reported


@pytest.mark.parametrize("candidate,dropped", [
    ("{srv}/alias/sessions", True),  # symlink alias into the refused dir
    ("{srv}/hermes2/../hermes/sessions", True),  # .. back into it
    ("{srv}/hermes/../hermes2", False),  # .. out of it
    ("{srv}/hermes2", False),  # common-prefix sibling
])
def test_containment_is_judged_on_the_resolved_path(docker_run_argv, live_env_registry, service, candidate, dropped):
    env, _ = docker_run_argv(service)
    env.env_type = "docker"
    path = candidate.format(srv=service.parent)
    terminal_tool.record_session_cwd("svc-session", path)

    assert (terminal_tool._sanitize_cwd_for_live_env(env, path) is None) is dropped
    resolved = terminal_tool._resolve_command_cwd(
        workdir=None, default_cwd="/workspace", session_key="svc-session", env_type="docker",
        mounted_host=str(service), env=env)
    assert resolved == ("/workspace" if dropped else path)


def test_a_prefix_named_volume_does_not_count_as_the_workspace_mount(docker_run_argv, service, tmp_path):
    """Only a volume whose destination is exactly /workspace replaces the sandbox's own /workspace."""
    cache = tmp_path / "cache"
    cache.mkdir()

    _, argv = docker_run_argv(service, volumes=[f"{cache}:/workspace-cache"])

    assert "--tmpfs" in argv and "/workspace:rw,exec,size=10g" in argv
    assert argv[argv.index("-w") + 1] == "/workspace"
