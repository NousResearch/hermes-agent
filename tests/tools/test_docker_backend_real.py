"""The Docker terminal backend against a real daemon and a real container.

Every other Docker backend test mocks ``subprocess`` or the docker CLI. These run
``terminal_tool`` and the file tools with ``TERMINAL_ENV=docker`` end to end, so
a broken ``docker run``/``docker exec`` argv, snapshot bootstrap, cwd tracking or
env forwarding fails here instead of on a user's machine.

Armed by ``HERMES_TEST_DOCKER_IMAGE`` (a small public image with bash, e.g.
``debian:13-slim``); the remote-backends CI lane sets it. Skipped otherwise. Once
armed a missing daemon FAILS rather than skips: a lane that reports green over
zero coverage is the state this file exists to end.
"""

import json
import os
import shlex
import subprocess
import uuid

import pytest

_IMAGE = os.getenv("HERMES_TEST_DOCKER_IMAGE", "")

pytestmark = pytest.mark.skipif(not _IMAGE, reason="HERMES_TEST_DOCKER_IMAGE not set")


@pytest.fixture
def docker_task(monkeypatch):
    """A fresh docker-backed task: own container, removed (not left running) afterwards."""
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_IMAGE", _IMAGE)
    monkeypatch.setenv("TERMINAL_DOCKER_IMAGE_PINNED", "1")
    # Remove the container at cleanup instead of leaving it for cross-process reuse,
    # and never sweep the host's other hermes containers.
    monkeypatch.setenv("TERMINAL_DOCKER_PERSIST_ACROSS_PROCESSES", "false")
    monkeypatch.setenv("TERMINAL_DOCKER_ORPHAN_REAPER", "false")
    monkeypatch.setenv("TERMINAL_CONTAINER_DISK", "0")
    monkeypatch.setenv("TERMINAL_DOCKER_ENV", json.dumps({"HERMES_RB_STATIC": "from-config"}))
    monkeypatch.setenv("TERMINAL_DOCKER_FORWARD_ENV", json.dumps(["HERMES_RB_FORWARDED"]))
    monkeypatch.setenv("HERMES_RB_FORWARDED", "from-host")
    monkeypatch.setenv("HERMES_RB_NOT_FORWARDED", "must-stay-on-host")
    task_id = f"rb-docker-{uuid.uuid4().hex[:8]}"
    yield task_id
    _teardown(task_id)


def _env_key(task_id) -> str:
    # Without a session key, persistent Docker collapses every task onto the profile's
    # container key ("default" here), exactly as a CLI run does.
    from tools.terminal_tool import _resolve_container_task_id

    return _resolve_container_task_id(task_id)


def _teardown(task_id):
    from terminal_backends.docker import DockerEnvironment
    from terminal_backends.lifecycle import cleanup_vm

    cleanup_vm(_env_key(task_id), force_remove=True)
    assert DockerEnvironment.wait_for_all_teardowns(timeout=60)


def _run(command, task_id, **kwargs):
    from tools.terminal_tool import terminal_tool

    return json.loads(terminal_tool(command, task_id=task_id, **kwargs))


def _container_id(task_id) -> str | None:
    """The live env's container, confirmed running by the daemon itself."""
    from tools.terminal_tool import _active_environments

    env = _active_environments.get(_env_key(task_id))
    cid = getattr(env, "_container_id", None)
    if not cid:
        return None
    state = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", cid],
                           capture_output=True, text=True, timeout=30, check=False)
    return cid if state.stdout.strip() == "true" else None


def _container_exists(cid: str) -> bool:
    return subprocess.run(["docker", "inspect", cid], capture_output=True, timeout=30,
                          check=False).returncode == 0


def test_exec_runs_in_the_container_and_reports_exit_codes(docker_task):
    r = _run("echo hello-docker; cat /etc/os-release | head -1", docker_task)
    assert r["exit_code"] == 0, r
    assert "hello-docker" in r["output"]
    assert "Debian" in r["output"]  # ran in the image, not on the host
    assert _container_id(docker_task)

    failed = _run("echo before; exit 7", docker_task)
    assert failed["exit_code"] == 7
    assert "before" in failed["output"]


def test_cwd_persists_and_workdir_does_not(docker_task):
    assert _run("pwd", docker_task)["output"].strip() == "/root"
    _run("mkdir -p /workspace/proj && cd /workspace/proj", docker_task)
    assert _run("pwd", docker_task)["output"].strip() == "/workspace/proj"

    once = _run("pwd", docker_task, workdir="/usr")
    assert once["output"].strip() == "/usr"
    assert _run("pwd", docker_task)["output"].strip() == "/workspace/proj"


def test_cwd_removed_inside_the_container_falls_back_with_a_notice(docker_task):
    """#62169: once the session cwd was rm -rf'd every later command exited 126 at the wrapper's cd."""
    _run("mkdir -p /tmp/gone/sub && cd /tmp/gone/sub", docker_task)
    _run("rm -rf /tmp/gone", docker_task)
    recovered = _run("pwd", docker_task)
    assert recovered["exit_code"] == 0 and recovered["output"].strip() == "/tmp", recovered
    assert "/tmp/gone/sub no longer exists" in recovered["cwd_fallback"]
    refused = _run("echo ran", docker_task, workdir="/tmp/typo-dir")  # a named workdir never falls back
    assert refused["exit_code"] == 126 and "ran" not in refused["output"], refused


def test_deleted_container_workdir_does_not_block_exec():
    """#62169: ``docker exec`` inherits the container's creation-time ``-w``; once that directory is
    gone the OCI runtime refused every exec (exit 127, chdir error) before the shell's fallback ran."""
    from terminal_backends import streams
    from terminal_backends.docker import DockerEnvironment

    env = DockerEnvironment(image=_IMAGE, cwd="/tmp/project", task_id=f"rb-w-{uuid.uuid4().hex[:8]}",
                            persist_across_processes=False)
    try:
        assert env.execute("pwd")["output"].strip() == "/tmp/project"
        env.execute("rm -rf /tmp/project", cwd="/")
        recovered = env.execute("pwd", allow_cwd_fallback=True)
        assert recovered["returncode"] == 0 and recovered["output"].strip() == "/tmp", recovered
        assert recovered["cwd_fallback"]["requested"] == "/tmp/project", recovered
        refused = env.execute("echo ran", cwd="/tmp/project")  # a named workdir never falls back
        assert refused["returncode"] == 126 and "ran" not in refused["output"], refused
        probe = streams.run_in(env, ["pwd"], timeout=30)  # the stream/long-lived launch path
        assert probe.returncode == 0 and probe.stdout.strip() == b"/", probe
    finally:
        env.cleanup(force_remove=True)
        assert DockerEnvironment.wait_for_all_teardowns(timeout=60)


@pytest.fixture
def image_with_a_volume():
    """``_IMAGE`` plus a ``VOLUME`` line, as many database and application images carry. Made by
    ``docker commit`` of a never-started container: no builder, no pull."""
    tag = f"hermes-rb-volume:{uuid.uuid4().hex[:8]}"
    holder = f"hermes-rb-volume-{uuid.uuid4().hex[:8]}"
    subprocess.run(["docker", "create", "--name", holder, _IMAGE], check=True, capture_output=True, timeout=60)
    try:
        subprocess.run(["docker", "commit", "--change", "VOLUME /hermes-rb-volume", holder, tag],
                       check=True, capture_output=True, timeout=120)
    finally:
        subprocess.run(["docker", "rm", "-f", "-v", holder], capture_output=True, timeout=30, check=False)
    yield tag
    subprocess.run(["docker", "rmi", "-f", tag], capture_output=True, timeout=60, check=False)


@pytest.mark.parametrize("removal", ["teardown", "replaced", "reaped"])
def test_a_removed_container_takes_the_volumes_docker_made_for_it(image_with_a_volume, removal):
    """Docker gives every container of an image with a ``VOLUME`` line an anonymous volume, and
    keeps it after the container is removed unless the removal asks for it: one volume was left on
    disk for good per container Hermes removed, with nothing left that could reach it."""
    from terminal_backends.docker import DockerEnvironment, _container_identity, reap_orphan_containers

    # Its own Docker identity, so the stale-container sweep below sees this container only.
    key = f"rb-vol-{uuid.uuid4().hex[:8]}"

    def _env(image):
        return DockerEnvironment(image=image, cwd="/root", task_id=key, shared_container_key=key,
                                 persist_across_processes=removal != "teardown", image_pinned=True)

    def _docker(*argv):
        return subprocess.run(["docker", *argv], capture_output=True, text=True, timeout=60, check=False)

    env = _env(image_with_a_volume)
    cid = str(env._container_id)
    volumes = _docker("inspect", "-f", "{{range .Mounts}}{{.Name}} {{end}}", cid).stdout.split()
    try:
        assert len(volumes) == 1, volumes
        assert env.execute("echo data > /hermes-rb-volume/f")["returncode"] == 0
        if removal == "teardown":
            env.cleanup(force_remove=True)
        else:  # persistent: the session detaches and the container stays
            env.cleanup()
            assert DockerEnvironment.wait_for_all_teardowns(timeout=60)
            assert _container_exists(cid)
        if removal == "replaced":  # the configured image changed, so the old container is removed
            env = _env(_IMAGE)
            assert env._container_id != cid
        if removal == "reaped":  # it died with a Hermes that never came back for it
            assert _docker("stop", "-t", "0", cid).returncode == 0
            assert reap_orphan_containers(max_age_seconds=0, profile_filter=_container_identity(key)) == 1
        assert DockerEnvironment.wait_for_all_teardowns(timeout=60)
        assert not _container_exists(cid)
        assert [v for v in volumes if _docker("volume", "inspect", v).returncode == 0] == []
    finally:
        env.cleanup(force_remove=True)
        assert DockerEnvironment.wait_for_all_teardowns(timeout=60)
        _docker("rm", "-f", "-v", cid)
        _docker("volume", "rm", "-f", *volumes)


def test_exported_env_persists_between_commands(docker_task):
    _run("export HERMES_RB_EXPORTED='kept value'", docker_task)
    assert _run('echo "$HERMES_RB_EXPORTED"', docker_task)["output"].strip() == "kept value"
    _run("unset HERMES_RB_EXPORTED", docker_task)
    assert _run('echo "${HERMES_RB_EXPORTED-gone}"', docker_task)["output"].strip() == "gone"


def test_configured_and_forwarded_env_reach_the_container_and_nothing_else(docker_task):
    r = _run('echo "s=$HERMES_RB_STATIC f=$HERMES_RB_FORWARDED n=${HERMES_RB_NOT_FORWARDED:-unset}"',
             docker_task)
    assert r["output"].strip() == "s=from-config f=from-host n=unset"


def test_quoting_survives_the_docker_exec_hop(docker_task):
    payload = "it's \"quoted\" $HOME `tick` \\back"
    r = _run(f"printf '%s\\n' {shlex.quote(payload)}", docker_task)
    assert r["output"].rstrip("\n") == payload


def test_file_tools_write_and_read_inside_the_container(docker_task):
    from tools.builtin.files.tool import read_file_tool, write_file_tool

    content = "first line\nsecond: ünïcödé ✓\n"
    wrote = json.loads(write_file_tool("/workspace/notes.txt", content, task_id=docker_task))
    assert wrote.get("success", True) and "error" not in wrote, wrote

    # Byte-exact on disk (the tool output itself is trailing-newline-trimmed).
    assert _run("cat /workspace/notes.txt; echo; wc -c < /workspace/notes.txt", docker_task)[
        "output"].splitlines()[-1].strip() == str(len(content.encode()))
    assert _run("cat /workspace/notes.txt", docker_task)["output"] == content.rstrip("\n")
    read = json.loads(read_file_tool("/workspace/notes.txt", task_id=docker_task))
    assert "second: ünïcödé ✓" in read["content"], read


def test_home_survives_a_container_replacement(docker_task):
    """container_persistent (default on): /root is a host bind mount, so a file written
    there is still present after the container is removed and a new one starts."""
    _run("echo durable > /root/state.txt", docker_task)
    first = _container_id(docker_task)
    assert first
    _teardown(docker_task)
    assert not _container_exists(first)

    r = _run("cat /root/state.txt", docker_task)
    assert r["output"].strip() == "durable"
    second = _container_id(docker_task)
    assert second and second != first


@pytest.mark.parametrize("mount", [False, True])
def test_desktop_workspace_selection_and_recreation(
    docker_task, tmp_path, monkeypatch, mount
):
    """Desktop shares CLI's original sandbox unless a host workspace is actually selected for mounting."""
    from gateway.session_context import clear_session_vars, set_session_vars
    from tools import terminal_tool
    from tools.builtin.files.tool import read_file_tool
    from terminal_backends.lifecycle import cleanup_vm
    from terminal_backends.terminal_scope import reset_terminal_scope, set_terminal_scope
    from tui_gateway import server

    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "true")
    monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "false")
    monkeypatch.setenv("TERMINAL_SANDBOX_DIR", str(tmp_path / "sandboxes"))
    assert (
        _run("printf original > /workspace/identity.txt", docker_task)["exit_code"] == 0
    )
    original = _container_id(docker_task)
    assert original
    containers = []
    for index in range(2):
        workspace = tmp_path / f"project-{index}"
        workspace.mkdir()
        (workspace / "identity.txt").write_text(f"project-{index}", encoding="utf-8")
        sid = f"{docker_task}-desktop-{index}"
        tokens = set_session_vars(session_key=sid)
        # The gateway freezes the selected host workspace into the turn's terminal policy.
        terminal = {
            name: value
            for name, value in os.environ.items()
            if name.startswith("TERMINAL_")
        }
        terminal["TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE"] = str(mount).lower()
        terminal["TERMINAL_CWD"] = str(workspace) if mount else "/root"
        scope_token = set_terminal_scope(terminal)
        key = None
        try:
            vars(server)["_register_session_cwd"](
                {
                    "session_key": sid,
                    "cwd": str(workspace),
                    "explicit_cwd": True,
                    "source": "desktop",
                }
            )
            assert terminal_tool.resolve_task_overrides(sid)["cwd_source"] == (
                "session" if mount else "process"
            )
            key = _env_key(sid)
            expected = f"project-{index}" if mount else "original"
            for _ in range(2):
                result = _run("cat /workspace/identity.txt", sid)
                assert (
                    result["exit_code"] == 0 and result["output"].strip() == expected
                ), result
                read = json.loads(
                    read_file_tool("/workspace/identity.txt", task_id=sid)
                )
                assert expected in read.get("content", ""), read
                cid = _container_id(sid)
                assert cid
                containers.append(cid)
                if not mount:
                    assert key == "default"
                _teardown(sid)
        finally:
            if key is not None:
                cleanup_vm(key, force_remove=True)
            terminal_tool.clear_task_env_overrides(sid)
            reset_terminal_scope(scope_token)
            clear_session_vars(tokens)
    if mount:
        assert original not in containers
    else:
        assert containers[0] == original
    assert len(set(containers)) == len(containers)
    # Neither Desktop workspace nor recreating its container moves/deletes CLI's files.
    assert (
        _run("cat /workspace/identity.txt", docker_task)["output"].strip() == "original"
    )
