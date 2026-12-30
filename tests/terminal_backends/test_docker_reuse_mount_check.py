"""Which existing container the Docker backend reuses, given the cwd binds it carries.

Drives the real ``DockerEnvironment`` constructor and crash recovery with ``subprocess.run`` faked
(no daemon). Containers listed by ``docker ps`` answer ``docker inspect --format '{{json .Mounts}}'``
from the fixture.
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from terminal_backends import docker as docker_env

_real_run = subprocess.run


class FakeDocker:
    """``subprocess.run`` stand-in for pre-existing labeled containers.

    ``containers`` lists ``(container_id, state, binds)``; ``binds`` is a list of
    ``(source, destination[, rw])`` or a raw string answered as the inspect output, and ``None``
    makes that inspect fail. Each was created by an older process, so the environment fingerprint
    filter does not list it unless ``same_fingerprint`` is set.
    """

    def __init__(self):
        self.calls = []
        self.containers: list[tuple] = []
        self.same_fingerprint = False
        self.created_with: str | None = "null"  # ``.Config.Env`` of each of them; ``None`` makes that inspect fail
        self.image_env = "null"  # the same of a container started here

    def _mounts(self, cmd):
        binds = {cid: b for cid, _, b in self.containers}.get(cmd[-1])
        if binds is None:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Error: No such object")
        if isinstance(binds, str):
            return subprocess.CompletedProcess(cmd, 0, stdout=binds, stderr="")
        out = json.dumps([{"Type": "bind", "Source": s, "Destination": d, "RW": rw}
                          for s, d, rw in ((*b, True)[:3] for b in binds)])
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    def __call__(self, cmd, **kwargs):
        cmd = list(cmd) if isinstance(cmd, list) else cmd
        self.calls.append(cmd)
        sub = cmd[1] if isinstance(cmd, list) and len(cmd) > 1 else ""
        out = ""
        if sub == "run":
            out = "fresh-container\n"
        elif sub == "ps" and "{{.ID}}\t{{.State}}" in cmd:
            if self.same_fingerprint or not any(str(p).startswith("label=hermes-environment=") for p in cmd):
                out = "".join(f"{cid}\t{state}\n" for cid, state, _ in self.containers)
        elif sub == "inspect" and "{{json .Mounts}}" in cmd:
            return self._mounts(cmd)
        elif sub == "inspect" and "{{.Config.Image}}" in cmd:
            out = "python:3.11\n"
        elif sub == "inspect" and "{{json .Config.Env}}" in cmd:
            out = self.created_with if cmd[-1] in [cid for cid, *_ in self.containers] else self.image_env
            if out is None:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Error: No such object")
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    def ran(self, sub):
        return [c for c in self.calls if isinstance(c, list) and c[1:2] == [sub]]

    def inspected(self):
        return [c[-1] for c in self.ran("inspect") if "{{json .Mounts}}" in c]


@pytest.fixture
def docker(monkeypatch):
    docker_env._cgroup_limits_ok = True
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    fake = FakeDocker()
    monkeypatch.setattr(docker_env.subprocess, "run", fake)
    return fake


@pytest.fixture
def layout(tmp_path, monkeypatch):
    home = tmp_path / "home"
    profile = home / ".hermes" / "profiles" / "work"
    project = home / "projects" / "app"
    for path in (profile, project):
        path.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("HERMES_REAL_HOME", raising=False)
    # The guard also protects the OS account's root, read from the password database, not HOME.
    monkeypatch.setattr("hermes_constants._account_home", lambda: home)
    monkeypatch.setenv("HERMES_HOME", str(profile))
    return {"home": str(home), "project": str(project)}


@pytest.fixture
def make_env(docker, layout):
    def build(*, volumes=None, shared_key="team", extra_args=None, **settings):
        docker.calls.clear()
        return docker_env.DockerEnvironment(
            image="python:3.11", cwd="/workspace", task_id="reuse-check", volumes=volumes or [],
            host_cwd=layout["project"], auto_mount_cwd=True, persist_across_processes=True,
            shared_container_key=shared_key, extra_args=extra_args or [], **settings)

    return build


def _reuse(docker, make_env, path, **kwargs):
    """Container id picked on startup attach, or by crash recovery of an env that started fresh."""
    if path == "attach":
        return make_env(**kwargs)._container_id
    listed, docker.containers = docker.containers, []
    env = make_env(**kwargs)
    docker.containers = listed
    docker.calls.clear()
    assert env._recreate_container()
    return env._container_id


PATHS = pytest.mark.parametrize("path", ["attach", "recovery"])


@PATHS
def test_a_candidate_binding_the_home_is_skipped_and_left_running(docker, make_env, layout, path):
    """A shared key admits other profiles: the bind may be another session's own request, so the
    container is not removed, only not reused."""
    docker.containers = [("owner", "running", [(layout["home"], "/workspace")])]

    assert _reuse(docker, make_env, path) == "fresh-container"
    assert not docker.ran("rm")


@PATHS
def test_the_owner_that_requested_the_bind_still_reuses_it(docker, make_env, layout, path):
    docker.containers = [("owner", "running", [(layout["home"], "/workspace")])]

    assert _reuse(docker, make_env, path, volumes=[f"{layout['home']}:/workspace"]) == "owner"


@PATHS
def test_a_stopped_candidate_binding_the_home_is_not_removed_either(docker, make_env, layout, path):
    docker.containers = [("stale", "exited", [(layout["home"], "/workspace")])]

    assert _reuse(docker, make_env, path) == "fresh-container"
    assert not docker.ran("rm")


@PATHS
def test_a_fingerprint_match_is_still_inspected(docker, make_env, layout, path):
    """The fingerprint leaves out docker_extra_args mounts and folds temp-dir sources."""
    docker.containers = [("old", "running", [(layout["home"], "/workspace")])]
    docker.same_fingerprint = True

    assert _reuse(docker, make_env, path, shared_key="") == "fresh-container"
    assert docker.inspected() == ["old"] and not docker.ran("rm")


@PATHS
@pytest.mark.parametrize("output", [
    None, "", "not json", '{"Type": "bind"}', "[1]", "[{}]",
    '[{"Type": "bind", "Source": "/x"}]', '[{"Destination": "/workspace", "Source": "/x"}]',
    '[{"Type": "", "Destination": "/workspace", "Source": "/x"}]'])
def test_a_candidate_whose_mounts_cannot_be_read_is_skipped(docker, make_env, layout, path, output):
    docker.containers = [("unreadable", "running", output)]

    assert _reuse(docker, make_env, path) == "fresh-container"
    assert not docker.ran("rm")


@PATHS
def test_complete_entries_of_other_mount_types_do_not_block_reuse(docker, make_env, layout, path):
    """A named volume or tmpfs entry has no host source; with its type and destination present the
    answer is readable and only the cwd bind is judged."""
    docker.containers = [("good", "running", json.dumps([
        {"Type": "volume", "Name": "cache", "Source": "/var/lib/docker/volumes/cache/_data", "Destination": "/cache"},
        {"Type": "tmpfs", "Source": "", "Destination": "/scratch"},
        {"Type": "bind", "Source": layout["project"], "Destination": "/workspace", "RW": True}]))]

    assert _reuse(docker, make_env, path) == "good"


@PATHS
def test_a_good_candidate_behind_a_skipped_one_is_reused(docker, make_env, layout, path):
    docker.containers = [("unreadable", "running", None), ("refused", "running", [(layout["home"], "/workspace")]),
                         ("good", "running", [(layout["project"], "/workspace")])]

    assert _reuse(docker, make_env, path) == "good"
    assert not docker.ran("rm") and not docker.ran("run")


@pytest.mark.parametrize("listed", ["none", "stopped-own-bind", "shared-replacement"])
def test_recovery_rejudges_the_cwd_bind_that_now_points_into_the_home(docker, make_env, layout, listed):
    """Crash recovery checks the saved cwd bind again, while still accepting an eligible replacement."""
    env = make_env()
    project = Path(layout["project"])
    shutil.rmtree(project)
    project.symlink_to(layout["home"], target_is_directory=True)
    other = Path(layout["home"]) / "projects" / "other"
    other.mkdir()
    docker.containers = {
        "none": [], "stopped-own-bind": [("stopped", "exited", [(layout["project"], "/workspace")])],
        "shared-replacement": [("replacement", "running", [(str(other), "/workspace")])]}[listed]
    docker.calls.clear()

    recovered = env._recreate_container()

    assert not docker.ran("start") and not docker.ran("run")
    assert (recovered, env._container_id) == ((True, "replacement") if listed == "shared-replacement" else (False, None))


def test_running_candidates_are_tried_first_and_at_most_five(docker, make_env, layout):
    """The cap bounds inspections; a passing candidate past it is not tried."""
    docker.containers = [("stopped-good", "exited", [(layout["project"], "/workspace")]),
                         *((f"running-{i}", "running", None) for i in range(6))]

    assert make_env()._container_id == "fresh-container"
    assert docker.inspected() == [f"running-{i}" for i in range(5)]


def test_a_stopped_good_candidate_is_tried_after_the_running_ones(docker, make_env, layout):
    docker.containers = [("stopped-good", "exited", [(layout["project"], "/workspace")]),
                         ("running-bad", "running", None)]

    assert make_env()._container_id == "stopped-good"
    assert docker.inspected() == ["running-bad", "stopped-good"]


@pytest.mark.parametrize("volume,stale_rw,reused", [
    ("{home}:/workspace", True, True),
    ("{home}:/workspace:ro", False, True),
    ("{home}:/workspace:ro", True, False),
    ("{home}:/elsewhere", True, False),
    ("{home}:/elsewhere:ro", True, False),
])
def test_an_explicit_volume_only_covers_the_same_bind(docker, make_env, layout, volume, stale_rw, reused):
    docker.containers = [("old", "running", [(layout["home"], "/workspace", stale_rw)])]

    env = make_env(volumes=[volume.format(home=layout["home"])])

    assert (env._container_id == "old") is reused


@pytest.mark.parametrize("entry", [
    {"Type": "bind", "Destination": "/workspace/"},  # trailing slash still names /workspace
    {"Type": "bind", "Destination": "/workspace"},  # no RW field: writable, so a :ro request does not cover it
])
def test_inspect_entry_spellings_are_judged_like_the_plain_form(docker, make_env, layout, entry):
    docker.containers = [("old", "running", json.dumps([{**entry, "Source": str(layout["home"])}]))]

    env = make_env(volumes=[f"{layout['home']}:/workspace:ro"])

    assert env._container_id == "fresh-container"
    assert not docker.ran("rm")


@pytest.mark.parametrize("extra,reused", [
    (["-v", "{home}:/workspace"], True),
    (["--volume", "{home}:/workspace"], False),
    (["--volume={home}:/workspace"], False),
    (["--mount", "type=bind,source={home},target=/workspace"], False),
])
def test_only_a_separate_v_pair_in_extra_args_counts_as_the_own_request(docker, make_env, layout, extra, reused):
    """Documented limit: other spellings in docker_extra_args are not parsed, so reuse is skipped and
    a fresh container starts (use docker_volumes for a bind reuse should accept)."""
    docker.containers = [("owner", "running", [(layout["home"], "/workspace")])]

    env = make_env(extra_args=[a.format(home=layout["home"]) for a in extra])

    assert (env._container_id == "owner") is reused
    assert not docker.ran("rm")


@pytest.mark.parametrize("reported", [
    "/host_mnt{home}", "/run/desktop/mnt/host{home}",
    "/mnt/wsl/docker-desktop-bind-mounts/Ubuntu/0123abcd",
    "/run/desktop/mnt/host/wsl/docker-desktop-bind-mounts/Ubuntu/0123abcd",
])
def test_docker_desktop_bind_sources_are_judged_as_host_paths(docker, make_env, layout, reported):
    """A mappable Desktop prefix is judged as the host path it stands for; an unmappable WSL source
    cannot be verified. Either way the container is skipped."""
    docker.containers = [("old", "running", [(reported.format(home=layout["home"]), "/workspace")])]

    assert make_env()._container_id == "fresh-container"


def test_a_desktop_spelled_project_bind_is_reused(docker, make_env, layout):
    docker.containers = [("old", "running", [(f"/host_mnt{layout['project']}", "/workspace")])]

    assert make_env()._container_id == "old"


@pytest.mark.parametrize("source,reused", [
    ("{home}/.hermes/profiles/other", False), ("{srv}/other-home", False), ("{srv}/next-to-it", True)])
def test_a_bind_of_a_sibling_profile_linked_outside_the_root_is_not_reused(docker, make_env, layout, source, reused):
    srv = Path(layout["home"]).parent / "srv"
    for name in ("other-home", "next-to-it"):
        (srv / name).mkdir(parents=True)
    (Path(layout["home"]) / ".hermes" / "profiles" / "other").symlink_to(srv / "other-home", target_is_directory=True)
    docker.containers = [("old", "running", [(source.format(home=layout["home"], srv=srv), "/workspace")])]

    assert (make_env()._container_id == "old") is reused


@PATHS
def test_container_mounts_are_those_of_the_shared_container_attached_to(docker, make_env, layout, path):
    """Another process started it, and its volumes can differ from the ones asked for here."""
    theirs = [("owner", "running", json.dumps([
        {"Type": "bind", "Source": layout["project"], "Destination": "/workspace"},
        {"Type": "bind", "Source": "/host_mnt/srv/share/aws", "Destination": "/root/.aws"},
        {"Type": "bind", "Source": "/mnt/wsl/docker-desktop-bind-mounts/Ubuntu/0123abcd", "Destination": "/data"},
        {"Type": "bind", "Source": "/mnt/wsl/docker-desktop-bind-mounts/Ubuntu/4567cdef", "Destination": "/unknown"},
        {"Type": "volume", "Name": "r", "Source": "/var/lib/docker/volumes/r/_data", "Destination": "/data/out"}]))]
    docker.containers = theirs if path == "attach" else []
    env = make_env(volumes=["/srv/share:/data/", "/srv/mine:/mine", "C:/mine:/win", "named:/cache"])
    if path == "recovery":
        assert {("/srv/share", "/data/"), ("/srv/mine", "/mine"), ("C:/mine", "/win"), (None, "/cache"),
                (layout["project"], "/workspace"), *env._sandbox_mounts} <= set(env.container_mounts())
        docker.containers = theirs
        assert env._recreate_container()

    assert env._container_id == "owner"
    assert env.container_mounts() == [
        (layout["project"], "/workspace"), ("/host_mnt/srv/share/aws", "/root/.aws"), ("/srv/share/aws", "/root/.aws"),
        ("/srv/share", "/data"), (None, "/unknown"), (None, "/data/out")]


def test_container_mounts_of_a_skipped_candidate_do_not_count(docker, make_env, layout):
    docker.containers = [("refused", "running", [(layout["home"], "/workspace")])]
    env = make_env(volumes=["/srv/share:/data"])
    assert env._container_id == "fresh-container"
    assert ("/srv/share", "/data") in env.container_mounts() and (layout["home"], "/workspace") not in env.container_mounts()


def test_container_mounts_keep_the_spelling_of_the_setting(docker, make_env, layout):
    """Docker Desktop for WSL reports ``/mnt/c/...`` in a form that does not lead back to it."""
    docker.containers = [("own", "running", [("/run/desktop/mnt/host/c/share", "/data")])]
    docker.same_fingerprint = True
    env = make_env(volumes=["/mnt/c/share:/data"], shared_key="")
    assert env._container_id == "own" and ("/mnt/c/share", "/data") in env.container_mounts()


def test_real_paths_are_the_containers_own_answers(docker, make_env, monkeypatch):
    env = make_env()
    asked = ["/root/.netrc", "/root/loop", "/root/my docs"]
    seen, answer = [], subprocess.CompletedProcess([], 0, "/root/.netrc\0/data/ne trc\0/root/loop\0\0/root/my docs\0/root/my docs\0", "")

    def answered(cmd, **kwargs):
        if any("\0" in arg or "\ud800" in arg for arg in cmd):
            raise ValueError("no argument can spell it")
        seen.append((cmd[:5], cmd[-len(asked):], kwargs["timeout"] <= 10))
        return answer

    monkeypatch.setattr(docker_env.subprocess, "run", answered)
    assert env.real_paths(asked) == {asked[0]: "/data/ne trc", asked[2]: "/root/my docs"}  # "" is no answer
    # in ``/``: an exec in the container's own start folder fails once that folder is gone
    assert seen == [(["/usr/bin/docker", "exec", "-w", "/", env._container_id], asked, True)]
    assert env.real_paths(["/a\0b"]) == {} and env.real_paths(["/a\ud800b"]) == {}
    for answer in (subprocess.CompletedProcess([], 1, "/x\0/x\0/x\0", "gone"), subprocess.CompletedProcess([], 0, "/x\0", "")):
        assert env.real_paths(asked) == {}  # it failed; half an answer
    seen.clear()
    env._container_id = None
    assert env.real_paths(asked) == {} and not seen


def test_real_paths_of_a_container_removed_during_the_call(docker, make_env, monkeypatch):
    """Idle cleanup on another thread clears the id at any moment; an argument that is None raises TypeError."""
    env = make_env()
    ids = iter(["own"])
    monkeypatch.setattr(type(env), "_container_id", property(lambda self: next(ids, None)), raising=False)
    env.real_paths(["/root/.netrc"])
    assert docker.ran("exec")[-1][4] == "own"


@pytest.mark.platforms("linux")
def test_real_paths_script_follows_links(docker, make_env, tmp_path, monkeypatch):
    """``sh`` here in place of ``docker exec``: a container is Linux, and macOS ``readlink`` answers a loop or a
    missing folder in another way."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "ne trc").write_text("x", encoding="utf-8")
    (tmp_path / ".netrc").symlink_to(tmp_path / "data" / "ne trc")
    (tmp_path / ".ssh").symlink_to(tmp_path / "missing" / "keys")
    (tmp_path / "loop").symlink_to("loop")
    (tmp_path / "gone").symlink_to("data/gone")
    for name in ("profiles/my work", "profiles/.staged", "empty"):
        (tmp_path / name / "auth").mkdir(parents=True)
    (tmp_path / "profiles" / "my work" / "auth.json").symlink_to("../../data/ne trc")
    (tmp_path / "link").symlink_to("profiles")
    env = make_env()
    asked = [str(tmp_path / name) for name in (".netrc", "report.pdf", ".ssh", "loop", "data", "gone")]
    monkeypatch.setattr(docker_env.subprocess, "run", lambda cmd, **kwargs: _real_run(cmd[5:], **kwargs))
    real = str(tmp_path.resolve())
    assert env.real_paths(asked) == {
        asked[0]: f"{real}/data/ne trc", asked[4]: f"{real}/data", asked[5]: f"{real}/data/gone"}  # nothing for what is not there
    assert env.real_paths([f"{tmp_path}/{name}/" for name in ("link", "missing", "empty/auth")], ["auth.json", "auth"]) == {
        f"{tmp_path}/link/my work/auth.json": f"{real}/data/ne trc", f"{tmp_path}/link/my work/auth": f"{real}/profiles/my work/auth",
        f"{tmp_path}/link/.staged/auth": f"{real}/profiles/.staged/auth"}


@pytest.mark.parametrize("started_with, homes", [
    ({"env": {"HOME": "/workspace"}}, ["/workspace"]),
    ({"forward_env": ["HOME"]}, ["/home/forwarded"]),
    ({"env": {"HOME": "/workspace"}, "forward_env": ["HOME"]}, ["/workspace", "/home/forwarded"]),
    ({"extra_args": ["-e", "HOME=/a", "--env", "HOME=/b", "--env=HOME=/c", "-e", "HOMEPAGE=/d"]}, ["/a", "/b", "/c"]),
    ({}, []),
])
def test_container_homes_are_those_it_was_started_with(docker, make_env, monkeypatch, started_with, homes):
    monkeypatch.setenv("HOME", "/home/forwarded")
    env = make_env(**started_with)
    monkeypatch.setenv("HOME", "/home/later")
    assert env.container_homes() == homes


@PATHS
@pytest.mark.parametrize("created_with, homes", [
    ('["PATH=/bin", "HOME=/workspace", "HOMEPAGE=/d"]', ["/workspace"]), ("null", []), ("[1]", []), ("7", []), ("", []),
    (None, []),
])
def test_container_homes_of_an_attached_container_are_its_own(docker, make_env, layout, path, created_with, homes):
    """``docker_env`` was edited and Hermes restarted: the container taken over keeps the home it was created with."""
    docker.containers, docker.created_with = [("owner", "running", [(layout["project"], "/workspace")])], created_with
    env = make_env() if path == "attach" else None
    if env is None:
        listed, docker.containers = docker.containers, []
        env = make_env()
        assert env.container_homes() == []
        docker.containers = listed
        assert env._recreate_container()
    assert env._container_id == "owner" and env.container_homes() == homes
    env._container_id = "fresh-container"  # it was replaced
    assert env.container_homes() == []


@pytest.mark.parametrize("recreated", [False, True])
def test_container_homes_of_a_fresh_container_include_the_images(docker, make_env, layout, recreated):
    docker.image_env = '["PATH=/bin", "HOME=/workspace"]'
    docker.containers = [("owner", "running", [(layout["project"], "/workspace")])] if recreated else []
    env = make_env()
    if recreated:
        assert env._container_id == "owner" and env.container_homes() == []
        docker.containers = []
        assert env._recreate_container()
    docker.calls.clear()  # asked at the start, not during a check
    assert env._container_id == "fresh-container" and env.container_homes() == ["/workspace"]
    assert not docker.calls


def test_a_failed_look_at_the_containers_home_is_repeated_later(docker, make_env, layout, monkeypatch):
    """The daemon stalled once. One that keeps failing is not asked at every check: it runs on the event loop."""
    docker.containers, docker.created_with = [("owner", "running", [(layout["project"], "/workspace")])], None
    env, now = make_env(), docker_env.time.monotonic()
    docker.calls.clear()
    assert env.container_homes() == env.container_homes() == [] and not docker.calls
    monkeypatch.setattr(docker_env.time, "monotonic", lambda: now + 3600)
    assert env.container_homes() == env.container_homes() == [] and len(docker.calls) == 1
    docker.created_with = '["HOME=/workspace"]'
    monkeypatch.setattr(docker_env.time, "monotonic", lambda: now + 7200)
    assert env.container_homes() == ["/workspace"] and len(docker.calls) == 2
    monkeypatch.setattr(docker_env.time, "monotonic", lambda: now + 10800)  # an answer is kept
    assert env.container_homes() == ["/workspace"] and len(docker.calls) == 2
