import base64
import io
import threading

import pytest

from hermes_cli import ssh_workspace_fs
from hermes_cli.ssh_workspace_fs import SshWorkspaceFs, SshWorkspaceFsError


class FakeEnv:
    cwd = "/srv/repos"
    timeout = 30
    _remote_home = "/home/dev"

    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def execute(self, command, **kwargs):
        self.calls.append((command, kwargs))
        return self.results.pop(0)


def _entry(name: str, path: str, kind: str) -> str:
    return "\t".join(
        (
            base64.b64encode(name.encode()).decode(),
            base64.b64encode(path.encode()).decode(),
            kind,
        )
    )


def test_ssh_workspace_fs_lists_and_reads_remote_paths():
    env = FakeEnv(
        [
            {
                "returncode": 0,
                "output": "\n".join(
                    [
                        _entry("z.txt", "/srv/repos/z.txt", "f"),
                        _entry("src", "/srv/repos/src", "d"),
                        _entry("node_modules", "/srv/repos/node_modules", "d"),
                    ]
                ),
            },
            {
                "returncode": 0,
                "output": "__HERMES_FS_SIZE__:5\naGVsbG8=\n",
            },
        ]
    )
    backend = SshWorkspaceFs(env)

    listing = backend.list_dir("/srv/repos", {"node_modules"})
    data, size, path = backend.read_bytes("README.md", max_bytes=100, read_limit=50)

    assert listing == {
        "entries": [
            {"name": "src", "path": "/srv/repos/src", "isDirectory": True},
            {"name": "z.txt", "path": "/srv/repos/z.txt", "isDirectory": False},
        ]
    }
    assert (data, size, path) == (b"hello", 5, "/srv/repos/README.md")
    assert 'p=/srv/repos' in env.calls[0][0]
    assert 'p=/srv/repos/README.md' in env.calls[1][0]
    assert 'if [ "$size" -gt 100 ]' in env.calls[1][0]
    assert 'set -o pipefail; head -c 50 < "$p" | base64' in env.calls[1][0]


def test_ssh_workspace_fs_maps_remote_size_failure():
    env = FakeEnv([{"returncode": 47, "output": "__HERMES_FS_ERROR__:EFBIG\n"}])
    backend = SshWorkspaceFs(env)

    with pytest.raises(SshWorkspaceFsError, match="EFBIG") as raised:
        backend.read_bytes("/srv/repos/large.bin", max_bytes=3)

    assert raised.value.code == "EFBIG"


def test_ssh_workspace_fs_inspects_resolved_file_before_streaming(monkeypatch):
    resolved = "/srv/repos/.env"
    encoded = base64.b64encode(resolved.encode()).decode()
    env = FakeEnv(
        [{"returncode": 0, "output": f"__HERMES_FS_TARGET__:{encoded}\n__HERMES_FS_SIZE__:6\n"}]
    )
    backend = SshWorkspaceFs(env)

    target, size = backend.inspect_file("safe-link")

    assert (target, size) == (resolved, 6)
    assert "realpath \"$p\"" in env.calls[0][0]

    class FakeProcess:
        def __init__(self):
            self.stdout = io.BytesIO(b"streamed")

        def poll(self):
            return 0

        def wait(self):
            return 0

    process = FakeProcess()
    env._build_ssh_command = lambda: ["ssh", "dev@example.com"]
    monkeypatch.setattr(ssh_workspace_fs.subprocess, "Popen", lambda *args, **kwargs: process)

    assert b"".join(backend.stream_file(target, chunk_size=3)) == b"streamed"


def test_ssh_workspace_factory_disables_agent_file_sync(monkeypatch):
    created = []

    class FakeSshEnvironment:
        def __init__(self, **kwargs):
            created.append(kwargs)
            self.cwd = kwargs["cwd"]
            self.timeout = kwargs["timeout"]
            self._remote_home = "/home/dev"

        def cleanup(self):
            pass

    monkeypatch.setattr(ssh_workspace_fs, "SSHEnvironment", FakeSshEnvironment)
    monkeypatch.setattr(ssh_workspace_fs, "_BACKENDS", {})

    backend = ssh_workspace_fs.get_ssh_workspace_fs(
        "remote-dev",
        {
            "backend": "ssh",
            "cwd": "/srv/repos",
            "ssh_host": "ssh.example",
            "ssh_user": "dev",
            "ssh_port": 2222,
            "ssh_key": "/keys/id_ed25519",
            "timeout": 45,
        },
    )

    assert backend is not None
    assert backend.cwd == "/srv/repos"
    assert created == [
        {
            "host": "ssh.example",
            "user": "dev",
            "cwd": "/srv/repos",
            "timeout": 45,
            "port": 2222,
            "key_path": "/keys/id_ed25519",
            "sync_files": False,
            "passthrough_env": False,
        }
    ]


def _ssh_terminal(host: str) -> dict:
    return {"backend": "ssh", "cwd": "/srv/repos", "ssh_host": host, "ssh_user": "dev"}


# Notified whenever a fake dial starts or a recording lock sees a contended acquire, so a test can
# wait for "the other caller is now blocked or dialing" without sleeping.
_progress = threading.Condition()


class _RecordingLock:
    """A lock that records which thread had to wait for it."""

    def __init__(self, key, waits: list):
        self._key, self._waits, self._lock = key, waits, threading.Lock()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if self._lock.acquire(blocking=False):
            return True
        with _progress:
            self._waits.append((self._key, threading.current_thread().name))
            _progress.notify_all()
        return self._lock.acquire(blocking, timeout) if blocking else False

    def release(self) -> None:
        self._lock.release()

    def locked(self) -> bool:
        return self._lock.locked()

    __enter__ = acquire

    def __exit__(self, *exc) -> None:
        self.release()


class _RecordingLocks(dict):
    """Stands in for the factory's lock dicts: every lock it hands out is a ``_RecordingLock``."""

    def __init__(self, waits: list):
        super().__init__()
        self.waits = waits

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = _RecordingLock(key, self.waits)
        return self[key]


@pytest.fixture
def lock_waits(monkeypatch) -> list:
    """Swap the factory's lock dicts for recording ones; returns the (lock key, thread name) waits."""
    waits: list = []
    monkeypatch.setattr(ssh_workspace_fs, "_DIAL_LOCKS", _RecordingLocks(waits))
    monkeypatch.setattr(ssh_workspace_fs, "_ENDPOINT_LOCKS", _RecordingLocks(waits), raising=False)
    return waits


@pytest.fixture
def gated_ssh(monkeypatch):
    """A fake SSHEnvironment that records each dial; a dial to a ``hanging`` host blocks until ``release``."""

    class GatedSshEnvironment:
        created: list = []
        cleaned: list = []
        hanging: set = set()
        failing: set = set()
        dialing = threading.Event()
        release = threading.Event()

        def __init__(self, **kwargs):
            with _progress:
                self.created.append(kwargs["host"])
                _progress.notify_all()
            if kwargs["host"] in self.hanging:
                self.dialing.set()
                self.release.wait(5)
            if kwargs["host"] in self.failing:
                raise OSError("connection timed out")
            self.host = kwargs["host"]
            self.cwd = kwargs["cwd"]
            self.timeout = kwargs["timeout"]
            self._remote_home = "/home/dev"

        def cleanup(self):
            self.cleaned.append(self.host)

    monkeypatch.setattr(ssh_workspace_fs, "SSHEnvironment", GatedSshEnvironment)
    monkeypatch.setattr(ssh_workspace_fs, "_BACKENDS", {})
    yield GatedSshEnvironment
    GatedSshEnvironment.release.set()


def test_ssh_workspace_factory_serves_other_profiles_while_one_host_hangs(gated_ssh):
    gated_ssh.hanging.add("down.example")
    results: dict = {}

    def open_profile(profile_key: str, host: str) -> None:
        results[profile_key] = ssh_workspace_fs.get_ssh_workspace_fs(profile_key, _ssh_terminal(host))

    down = threading.Thread(target=open_profile, args=("down", "down.example"), daemon=True)
    up = threading.Thread(target=open_profile, args=("up", "up.example"), daemon=True)
    down.start()
    try:
        assert gated_ssh.dialing.wait(5)
        up.start()
        up.join(2)
        assert not up.is_alive(), "a hanging dial on one profile blocked another profile"
        assert results["up"].cwd == "/srv/repos"
        assert "down" not in results
    finally:
        gated_ssh.release.set()
        down.join(5)
        if up.ident is not None:
            up.join(5)
    assert results["down"] is not None


def test_ssh_workspace_factory_dials_one_profile_once_for_concurrent_requests(gated_ssh, lock_waits):
    gated_ssh.hanging.add("ssh.example")
    backends: list = []

    def open_profile() -> None:
        backends.append(ssh_workspace_fs.get_ssh_workspace_fs("remote-dev", _ssh_terminal("ssh.example")))

    threads = [threading.Thread(target=open_profile, name=f"caller-{i}", daemon=True) for i in range(2)]
    threads[0].start()
    assert gated_ssh.dialing.wait(5)
    threads[1].start()
    # Release the first dial only once the second caller is provably contending: either waiting on
    # a lock or (without one) already dialing a second connection.
    with _progress:
        assert _progress.wait_for(
            lambda: any(name == "caller-1" for _, name in lock_waits) or len(gated_ssh.created) > 1, timeout=5)
    gated_ssh.release.set()
    for thread in threads:
        thread.join(5)
        assert not thread.is_alive()

    assert gated_ssh.created == ["ssh.example"]
    assert len(backends) == 2 and backends[0] is backends[1]


def test_ssh_workspace_factory_replaces_changed_config_and_drops_failed_redial(gated_ssh):
    first = ssh_workspace_fs.get_ssh_workspace_fs("remote-dev", _ssh_terminal("old.example"))
    assert ssh_workspace_fs.get_ssh_workspace_fs("remote-dev", _ssh_terminal("old.example")) is first

    second = ssh_workspace_fs.get_ssh_workspace_fs("remote-dev", _ssh_terminal("new.example"))
    assert second is not first
    assert gated_ssh.cleaned == ["old.example"]

    gated_ssh.failing.add("down.example")
    with pytest.raises(SshWorkspaceFsError, match="Could not connect") as raised:
        ssh_workspace_fs.get_ssh_workspace_fs("remote-dev", _ssh_terminal("down.example"))

    assert raised.value.code == "ECONN"
    assert gated_ssh.cleaned == ["old.example", "new.example"]
    assert "remote-dev" not in ssh_workspace_fs._BACKENDS


def test_ssh_workspace_factory_closes_replaced_connection_before_dialing_new_key(monkeypatch):
    """A key change on the same endpoint must not validate through the old key's control master."""
    events: list = []
    open_masters: set = set()

    class SharedSocketSsh:
        # Like SSHEnvironment, the control socket is keyed on user@host:port only, so a dial with
        # a new key reuses an open master and cleanup() closes it for every env on that endpoint.
        def __init__(self, **kwargs):
            self.key_path = kwargs["key_path"]
            self.socket = f"{kwargs['user']}@{kwargs['host']}:{kwargs['port']}"
            events.append(("dial", self.key_path))
            if self.socket not in open_masters:
                if self.key_path == "/keys/revoked":
                    raise OSError("Permission denied (publickey)")
                open_masters.add(self.socket)
            self.cwd = kwargs["cwd"]
            self.timeout = kwargs["timeout"]
            self._remote_home = "/home/dev"

        def cleanup(self):
            events.append(("cleanup", self.key_path))
            open_masters.discard(self.socket)

    monkeypatch.setattr(ssh_workspace_fs, "SSHEnvironment", SharedSocketSsh)
    monkeypatch.setattr(ssh_workspace_fs, "_BACKENDS", {})

    def open_with(key: str):
        return ssh_workspace_fs.get_ssh_workspace_fs("remote-dev", {**_ssh_terminal("ssh.example"), "ssh_key": key})

    open_with("/keys/old")
    replacement = open_with("/keys/new")
    assert events == [("dial", "/keys/old"), ("cleanup", "/keys/old"), ("dial", "/keys/new")]
    assert open_masters == {"dev@ssh.example:22"}
    assert ssh_workspace_fs._BACKENDS["remote-dev"][1] is replacement

    with pytest.raises(SshWorkspaceFsError, match="Could not connect") as raised:
        open_with("/keys/revoked")

    assert raised.value.code == "ECONN"
    assert events[3:] == [("cleanup", "/keys/new"), ("dial", "/keys/revoked")]
    assert "remote-dev" not in ssh_workspace_fs._BACKENDS


def test_ssh_workspace_factory_keeps_same_endpoint_cleanup_and_dial_apart(monkeypatch, lock_waits):
    """Profiles on one user@host:port share a control socket, so one's cleanup must not overlap
    another's dial: ``ssh -O exit`` then a peer's fresh master then our unlink deletes the peer's socket."""
    events: list = []
    sockets: dict = {}
    cleaning, release = threading.Event(), threading.Event()

    class SharedSocketSsh:
        def __init__(self, **kwargs):
            self.key_path = kwargs["key_path"]
            self.socket = f"{kwargs['user']}@{kwargs['host']}:{kwargs['port']}"
            with _progress:
                events.append(("dial", self.key_path))
                sockets.setdefault(self.socket, self.key_path)
                _progress.notify_all()
            self.cwd = kwargs["cwd"]
            self.timeout = kwargs["timeout"]
            self._remote_home = "/home/dev"

        def cleanup(self):
            events.append(("exit", self.key_path))
            sockets.pop(self.socket, None)  # the master exits and drops its socket
            cleaning.set()
            release.wait(5)
            events.append(("unlink", self.key_path, sockets.pop(self.socket, None)))

    monkeypatch.setattr(ssh_workspace_fs, "SSHEnvironment", SharedSocketSsh)
    monkeypatch.setattr(ssh_workspace_fs, "_BACKENDS", {})

    def open_with(profile_key: str, key: str):
        return ssh_workspace_fs.get_ssh_workspace_fs(profile_key, {**_ssh_terminal("ssh.example"), "ssh_key": key})

    open_with("alpha", "/keys/alpha-old")
    beta_done = threading.Event()

    def open_beta() -> None:
        open_with("beta", "/keys/beta")
        with _progress:
            beta_done.set()
            _progress.notify_all()

    alpha = threading.Thread(target=open_with, args=("alpha", "/keys/alpha-new"), name="alpha", daemon=True)
    beta = threading.Thread(target=open_beta, name="beta", daemon=True)
    alpha.start()
    try:
        assert cleaning.wait(5)
        beta.start()
        with _progress:
            assert _progress.wait_for(
                lambda: beta_done.is_set() or any(name == "beta" for _, name in lock_waits), timeout=5)
    finally:
        release.set()
        alpha.join(5)
        if beta.ident is not None:
            beta.join(5)
    assert not alpha.is_alive() and not beta.is_alive()

    assert events[:3] == [
        ("dial", "/keys/alpha-old"), ("exit", "/keys/alpha-old"), ("unlink", "/keys/alpha-old", None)]
    assert sorted(events[3:]) == [("dial", "/keys/alpha-new"), ("dial", "/keys/beta")]
    assert set(sockets) == {"dev@ssh.example:22"}


def test_ssh_workspace_factory_does_not_hold_unrelated_endpoint_locks(gated_ssh, lock_waits):
    """Moving a profile off a hanging endpoint waits only for that endpoint; others stay free."""
    first = ssh_workspace_fs.get_ssh_workspace_fs("remote-dev", _ssh_terminal("old.example"))
    gated_ssh.hanging.add("new.example")
    moved: list = []
    mover = threading.Thread(
        target=lambda: moved.append(ssh_workspace_fs.get_ssh_workspace_fs("remote-dev", _ssh_terminal("new.example"))),
        daemon=True)
    others: list = []
    opener = threading.Thread(
        target=lambda: others.append(ssh_workspace_fs.get_ssh_workspace_fs("other", _ssh_terminal("old.example"))),
        daemon=True)
    mover.start()
    try:
        assert gated_ssh.dialing.wait(5)
        assert gated_ssh.cleaned == ["old.example"]
        # The old endpoint's lock was released after cleanup, so another profile can dial it now.
        opener.start()
        opener.join(2)
        assert not opener.is_alive(), "a hanging dial on one endpoint blocked a dial on another"
        assert others[0] is not first
    finally:
        gated_ssh.release.set()
        mover.join(5)
        if opener.ident is not None:
            opener.join(5)
    assert moved and moved[0] is not first
    assert lock_waits == []


def test_ssh_workspace_factory_failed_cleanup_does_not_wedge_the_profile(gated_ssh, monkeypatch):
    first = ssh_workspace_fs.get_ssh_workspace_fs("remote-dev", _ssh_terminal("old.example"))
    assert first is not None

    def broken_cleanup():
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(first._env, "cleanup", broken_cleanup)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        ssh_workspace_fs.get_ssh_workspace_fs("remote-dev", _ssh_terminal("new.example"))

    assert not ssh_workspace_fs._DIAL_LOCKS["remote-dev"].locked()
    assert "remote-dev" not in ssh_workspace_fs._BACKENDS
    second = ssh_workspace_fs.get_ssh_workspace_fs("remote-dev", _ssh_terminal("new.example"))
    assert second is not first
    assert gated_ssh.created == ["old.example", "new.example"]


def test_ssh_workspace_fs_stat_file_parses_metadata_and_maps_errors():
    encoded_path = base64.b64encode(b"/srv/repos/report.html").decode()
    env = FakeEnv(
        [
            {
                "returncode": 0,
                "output": f"__HERMES_FS_TARGET__:{encoded_path}\n__HERMES_FS_META__:128 991 1700000001 1700000001\n",
            },
            {"returncode": 44, "output": "__HERMES_FS_ERROR__:ENOENT\n"},
            {"returncode": 45, "output": "__HERMES_FS_ERROR__:ENOTREG\n"},
            {"returncode": 0, "output": f"__HERMES_FS_TARGET__:{encoded_path}\n__HERMES_FS_META__:bad-size 1\n"},
        ]
    )
    backend = SshWorkspaceFs(env)

    resolved, size, meta = backend.stat_file("report.html")
    assert resolved == "/srv/repos/report.html"
    assert size == 128
    assert meta == "128 991 1700000001 1700000001"

    with pytest.raises(SshWorkspaceFsError) as missing:
        backend.stat_file("missing.html")
    assert missing.value.code == "ENOENT"

    with pytest.raises(SshWorkspaceFsError) as not_reg:
        backend.stat_file("/srv/repos")
    assert not_reg.value.code == "ENOTREG"

    with pytest.raises(SshWorkspaceFsError) as invalid:
        backend.stat_file("report.html")
    assert invalid.value.code == "EIO"


@pytest.mark.platforms("posix")
def test_ssh_workspace_fs_stat_file_shell_distinguishes_missing_from_non_regular(tmp_path):
    """GNU realpath succeeds for a missing final component; stat_file must report ENOENT, not ENOTREG."""
    import subprocess

    class LocalShellEnv:
        cwd = str(tmp_path)
        timeout = 10
        _remote_home = str(tmp_path)

        def execute(self, command, **kwargs):
            proc = subprocess.run(["sh", "-c", command], capture_output=True, text=True, check=False)
            return {"output": proc.stdout + proc.stderr, "returncode": proc.returncode}

    backend = SshWorkspaceFs(LocalShellEnv())
    present = tmp_path / "report.html"
    present.write_text("<h1>ok</h1>", encoding="utf-8")
    subdir = tmp_path / "dir"
    subdir.mkdir()
    dangling = tmp_path / "dangling.html"
    dangling.symlink_to(tmp_path / "never-existed.html")

    resolved, size, meta = backend.stat_file(str(present))
    assert resolved == str(present.resolve())
    assert size == len("<h1>ok</h1>")
    assert meta

    with pytest.raises(SshWorkspaceFsError) as missing:
        backend.stat_file(str(tmp_path / "missing-final-component.html"))
    assert missing.value.code == "ENOENT"

    with pytest.raises(SshWorkspaceFsError) as broken:
        backend.stat_file(str(dangling))
    assert broken.value.code == "ENOENT"

    with pytest.raises(SshWorkspaceFsError) as directory:
        backend.stat_file(str(subdir))
    assert directory.value.code == "ENOTREG"


def test_ssh_workspace_probes_succeed_under_multiplex_with_env_passthrough(monkeypatch, tmp_path):
    """Regression for #166472: Webapp SSH file probes, init_session, and ssh-rename-probe must not
    raise UnscopedSecretError on a multiplexed gateway when terminal.env_passthrough is configured."""
    import subprocess

    from agent import secret_scope
    from hermes_cli import profiles as profiles_mod, web_server
    from hermes_cli.config import invalidate_env_cache
    from starlette.testclient import TestClient
    from terminal_backends import env_passthrough, ssh as ssh_env
    from tests.waiting import wait_until

    work_home = tmp_path / "profiles" / "work"
    work_home.mkdir(parents=True)
    ssh_cfg = (
        "terminal:\n"
        "  backend: ssh\n"
        "  cwd: /srv/work\n"
        "  ssh_host: ssh.example\n"
        "  ssh_user: dev\n"
        "  env_passthrough:\n"
        "    - MY_SERVICE_KEY\n"
    )
    (tmp_path / "config.yaml").write_text(ssh_cfg, encoding="utf-8")
    (work_home / "config.yaml").write_text(ssh_cfg, encoding="utf-8")
    (tmp_path / ".env").write_text("MY_SERVICE_KEY=default-secret\n", encoding="utf-8")
    (work_home / ".env").write_text("MY_SERVICE_KEY=work-secret\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(profiles_mod, "_get_default_hermes_home", lambda: tmp_path)
    invalidate_env_cache()
    monkeypatch.setattr(env_passthrough, "_config_passthrough", {})
    monkeypatch.setattr(ssh_workspace_fs, "_BACKENDS", {})
    monkeypatch.setattr(ssh_workspace_fs, "_RENAME_PROBES_IN_FLIGHT", set())
    monkeypatch.setattr(ssh_env.shutil, "which", lambda tool: f"/usr/bin/{tool}")
    monkeypatch.setattr(
        ssh_env,
        "run_capture",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 0, stdout="/home/dev\n" if "HOME" in cmd[-1] else "ok\n", stderr=""
        ),
    )

    spawned_calls: list[tuple[list[str], dict | None]] = []

    class FakeProc:
        def __init__(self, out: str):
            self.stdout = io.StringIO(out)
            self.returncode = 0
            self.pid = None

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    def fake_popen(cmd, stdin_data=None, **kwargs):
        spawned_calls.append((list(cmd), kwargs.get("env")))
        script = cmd[-1]
        if "__HERMES_PY3_OK__" in script:
            return FakeProc("__HERMES_PY3_OK__")
        if "branch --show-current" in script:
            return FakeProc("main\n")
        return FakeProc("")

    monkeypatch.setattr(ssh_env, "_popen_bash", fake_popen)

    thread_errors: list[BaseException | None] = []
    prev_hook = threading.excepthook
    threading.excepthook = lambda args: thread_errors.append(args.exc_value)
    prev_auth = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False
    secret_scope.set_multiplex_active(True)
    try:
        client = TestClient(web_server.app, raise_server_exceptions=False)
        client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
        resp = client.get("/api/fs/default-cwd", params={"profile": "work"})
        assert resp.status_code == 200, resp.text
        assert resp.json() == {"cwd": "/srv/work", "branch": "main"}
        assert ssh_workspace_fs._BACKENDS["work"][1]._env._snapshot_ready is True

        terminal = {"backend": "ssh", "cwd": "/srv/work", "ssh_host": "ssh.example", "ssh_user": "dev"}
        assert ssh_workspace_fs.probe_ssh_rename_support_nonblocking("probe-work", terminal) is None
        wait_until(
            lambda: "probe-work" not in ssh_workspace_fs._RENAME_PROBES_IN_FLIGHT,
            what="ssh-rename-probe-probe-work finished",
        )
        assert thread_errors == []
        assert ssh_workspace_fs.probe_ssh_rename_support_nonblocking("probe-work", terminal) is True
    finally:
        secret_scope.set_multiplex_active(False)
        threading.excepthook = prev_hook
        if prev_auth is None:
            delattr(web_server.app.state, "auth_required")
        else:
            web_server.app.state.auth_required = prev_auth

    assert spawned_calls
    for cmd, env in spawned_calls:
        assert not any(arg.startswith("SendEnv=") for arg in cmd)
        assert env is None
