"""Engine updates read PM pins; boot retains installed bytes without downloading."""

from __future__ import annotations

import contextlib
import functools
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

import pm
from pm import paths
from pm.lock import Facts, Lockfile
from pm.store import tree_digest
from tests.hermes_cli import test_local_download_jobs

client = test_local_download_jobs.client


@pytest.fixture
def runtime_env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    store = home / "tools"
    lock_path = tmp_path / "lock.json"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(paths, "store_root", lambda: store)
    monkeypatch.setattr(paths, "lockfile_path", lambda: lock_path)
    lock = Lockfile(lock_path)
    lock.set_pin("llamacpp-cpu", "10412", {pm.current_target(): {
        "url": "https://example.invalid/cpu.zip", "sha256": "a" * 64,
    }})
    lock.save()
    return store, lock


def record_engine(store, version, digest="b" * 64):
    package = pm.get_package("llamacpp-cpu")
    target = pm.current_target()
    entry = store / package.store_entry(version, target)
    entry.mkdir(parents=True, exist_ok=True)
    binary = package.binary(entry, target)
    binary.write_bytes(b"installed engine fixture")
    record_engine_facts(store, version, digest)
    return binary


def record_engine_facts(store, version, digest="b" * 64):
    package, target = pm.get_package("llamacpp-cpu"), pm.current_target()
    entry = store / package.store_entry(version, target)
    Facts(store / "facts.json").record(package.name, version, entry.name, {}, store,
                                       target=target, artifacts=[digest], digest=tree_digest(entry))


def test_status_uses_pm_pin_and_ignores_legacy_tag(runtime_env, monkeypatch):
    from hermes_cli.web_routers import local_models as lm

    store, lock = runtime_env
    section = {"enabled": True, "backend": "cpu", "tag": "b99999"}
    monkeypatch.setattr(lm, "_runtime_section", lambda: section)
    monkeypatch.setattr(lm, "_state_endpoint", lambda: None)
    record_engine(store, "10362")
    status = lm.local_models_status()
    assert status["tag"] == "b10362"
    assert status["configured_tag"] == "b" + lock.version("llamacpp-cpu")
    assert status["runtime_installed"] and status["update_available"]
    section["enabled"] = False
    assert not lm.local_models_status()["update_available"]
    section["enabled"] = True
    record_engine(store, lock.version("llamacpp-cpu"), "a" * 64)
    assert not lm.local_models_status()["update_available"]


@pytest.mark.parametrize("enabled, staged, stop_during_install", [
    (True, True, None), (False, True, None), (True, False, None),
    (True, True, "current"), (True, True, "other"),
])
def test_install_after_bundle_upgrade_resumes_only_enabled_staged_models(
    runtime_env, client, tmp_path, monkeypatch, enabled, staged, stop_during_install,
):
    from hermes_cli.local_runtime import bootstrap, supervisor
    from hermes_cli.web_routers import local_models as lm

    store, lock = runtime_env
    shipped = tmp_path / "payload" / "tools"
    shipped.mkdir(parents=True)
    (shipped.parent / "manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(paths, "store_root", lambda: shipped)
    assert paths.writable_store_root() == store
    store.parent.mkdir(parents=True, exist_ok=True)
    (store.parent / "config.yaml").write_text(
        f"local_runtime:\n  backend: cpu\n  enabled: {str(enabled).lower()}\nmodel:\n  provider: llamacpp\n  default: mine\n",
        encoding="utf-8",
    )
    if staged:
        bootstrap.models_dir().mkdir(parents=True, exist_ok=True)
        (bootstrap.models_dir() / "mine.gguf").write_bytes(b"GGUF")
    installs, starts = [], []

    def install(name, **kwargs):
        installs.append((name, kwargs["explicit"]))
        if stop_during_install == "current":
            lm._set_runtime_enabled(False)
        elif stop_during_install == "other":
            other = store.parent / "profiles" / "other"
            other.mkdir(parents=True)
            (other / "config.yaml").write_text("local_runtime:\n  enabled: true\n", encoding="utf-8")
            with lm._config_profile_scope("other"):
                lm._stop_server()
                assert not lm._runtime_section()["enabled"]
        record_engine(store, lock.version(name), "a" * 64)

    monkeypatch.setattr(pm, "ensure", install)
    monkeypatch.setattr(bootstrap, "_SUPERVISOR", None)
    monkeypatch.setattr(bootstrap, "_SERVING_ENGINE", None)
    monkeypatch.setattr(bootstrap, "_generate_presets", lambda *args, **kwargs: None)
    monkeypatch.setattr(bootstrap, "_start_idle_sweeper", lambda *args: None)
    monkeypatch.setattr(supervisor.LlamaServerSupervisor, "start", lambda self: starts.append(self.binary))
    assert bootstrap.ensure_local_runtime(lm.config_mod.load_config()) is None
    assert not installs and not starts
    job = client.post("/api/local-models/runtime/install", json={}).json()
    result = test_local_download_jobs.poll(client, job["job_id"])
    assert result["status"] == "done", result
    assert installs == [("llamacpp-cpu", True)]
    should_start = enabled and staged and not stop_during_install
    assert starts == ([pm.installed_package("llamacpp-cpu").binary] if should_start else [])
    status = lm.local_models_status()
    assert status["active_model_id"] == "mine"
    assert status["enabled"] is (enabled and stop_during_install != "current")
    assert not list(shipped.iterdir())


@pytest.fixture
def repinned(runtime_env, monkeypatch):
    """An engine whose pin got new archives (signed copies) but no new version, so PM moves the very
    folder a server runs from; Windows refuses that while the server is up (#178198)."""
    from hermes_cli.local_runtime import binaries, bootstrap, supervisor

    store, lock = runtime_env
    version = lock.version("llamacpp-cpu")
    store.parent.mkdir(parents=True, exist_ok=True)
    binary = record_engine(store, version)
    bootstrap.models_dir().mkdir(parents=True, exist_ok=True)
    (bootstrap.models_dir() / "mine.gguf").write_bytes(b"GGUF")
    env = SimpleNamespace(binary=binary, version=version, store=store, events=[], up=[], start_error=None,
                          install_error=None, on_download=lambda: None, on_swap=lambda: None,
                          publish=lambda digest: record_engine(store, version, digest))

    def start(self):
        if env.start_error:
            raise env.start_error
        env.up.append(self.binary.parent)
        env.events.append(("start", self.port, self.models_max))

    def stop(self):
        env.up.clear()
        env.events.append("stop")

    def windows_install(name, *, progress, **kwargs):
        if binaries.installed_engine("cpu", allow_outdated=False) is not None:
            return  # PM leaves a current entry alone, as on a resume
        env.events.append("download")
        progress("download", 0, 0, "")
        env.on_download()
        progress("verify", 0, 0, "")
        env.on_swap()
        if binary.parent in env.up:
            raise pm.InstallError(name, "install failed: [WinError 32] The process cannot access the file")
        if env.install_error:
            raise pm.InstallError(name, env.install_error)
        env.publish("a" * 64)
        env.events.append("replace")

    monkeypatch.setattr(bootstrap, "_SUPERVISOR", None)
    monkeypatch.setattr(bootstrap, "_SERVING_ENGINE", None)
    monkeypatch.setattr(bootstrap, "_generate_presets", lambda *args, **kwargs: None)
    monkeypatch.setattr(bootstrap, "_admitted_models_max", lambda mdir, configured, tag=None: configured)
    monkeypatch.setattr(bootstrap, "_start_idle_sweeper", lambda *args: None)
    monkeypatch.setattr(supervisor.LlamaServerSupervisor, "start", start)
    monkeypatch.setattr(supervisor.LlamaServerSupervisor, "stop", stop)
    monkeypatch.setattr(pm, "ensure", windows_install)
    return env


def update_engine(client):
    job = client.post("/api/local-models/runtime/install", json={}).json()
    return test_local_download_jobs.poll(client, job["job_id"], until=("done", "error"))


def write_config(store, port, models_max):
    (store.parent / "config.yaml").write_text(
        f"local_runtime:\n  backend: cpu\n  enabled: true\n  port: {port}\n  models_max: {models_max}\n",
        encoding="utf-8")


@pytest.mark.parametrize("install_error", [None, "staged entry failed verification"])
def test_an_engine_update_brings_its_server_back_with_the_settings_it_ran_with(repinned, client, install_error):
    """The server is shared: the profile that updates may have another port and model limit."""
    from hermes_cli.local_runtime import bootstrap
    from hermes_cli.web_routers import local_models as lm

    write_config(repinned.store, 18555, 2)
    assert bootstrap.ensure_local_runtime(lm.config_mod.load_config()) is not None
    write_config(repinned.store, 18777, 4)
    repinned.install_error = install_error
    assert lm.local_models_status()["update_available"]

    result = update_engine(client)

    replaced = [] if install_error else ["replace"]
    assert repinned.events == [("start", 18555, 2), "download", "stop", *replaced, ("start", 18555, 2)]
    assert repinned.up == [repinned.binary.parent]
    assert not [key for key in result if key.startswith("_")]
    if install_error:
        assert install_error in result["error"]
    else:
        assert result["status"] == "done", result
        assert not lm.local_models_status()["update_available"]


@pytest.mark.parametrize("install_error", [None, "staged entry failed verification"])
def test_an_engine_update_is_not_done_while_its_server_stays_down(repinned, client, install_error):
    from agent.i18n import t
    from hermes_cli.local_runtime import bootstrap
    from hermes_cli.web_routers import local_models as lm

    write_config(repinned.store, 18555, 2)
    assert bootstrap.ensure_local_runtime(lm.config_mod.load_config()) is not None
    repinned.start_error = RuntimeError("port taken")
    repinned.install_error = install_error

    result = update_engine(client)

    assert result["status"] == "error", result
    assert t("local_models.restart_failed") in result["error"]
    assert (install_error or "") in result["error"]


@pytest.mark.platforms("posix")
def test_an_engine_another_live_hermes_runs_is_refused_before_the_download(repinned, client):
    """A terminal started the server and is still open: its server is not ours to stop."""
    from agent.i18n import t
    from hermes_cli.local_runtime import supervisor

    write_config(repinned.store, 18555, 2)
    shutil.copy(shutil.which("sleep"), repinned.binary)
    record_engine_facts(repinned.store, repinned.version)
    owner = subprocess.Popen(
        [sys.executable, "-c", RECORD_A_SERVER, str(repinned.binary), str(supervisor.state_path())],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    try:
        assert owner.stdout.readline().strip() == "up"
        result = update_engine(client)
        assert result["status"] == "error", result
        assert result["error"] == t("local_models.engine_in_use")
        assert repinned.events == []  # nothing downloaded, stopped or replaced
        server = json.loads(supervisor.state_path().read_text(encoding="utf-8"))
        assert psutil.Process(server["pid"]).status() != psutil.STATUS_ZOMBIE
    finally:
        owner.communicate(timeout=20)


# A second Hermes process: starts the "server", records it as the supervisor does, waits for EOF.
RECORD_A_SERVER = """
import json, os, pathlib, psutil, subprocess, sys
binary, state = sys.argv[1], pathlib.Path(sys.argv[2])
proc = subprocess.Popen([binary, "60"])
child, me = psutil.Process(proc.pid), psutil.Process()
state.parent.mkdir(parents=True, exist_ok=True)
state.write_text(json.dumps({"base_url": "http://127.0.0.1:18555/v1", "api_key": "k", "pid": child.pid,
    "create_time": child.create_time(), "executable": binary, "owner_pid": me.pid,
    "owner_create_time": me.create_time()}))
print("up", flush=True)
sys.stdin.read()
proc.kill(); proc.wait()
"""


def serve(repinned, port=18555, models_max=2):
    from hermes_cli.local_runtime import bootstrap
    from hermes_cli.web_routers import local_models as lm

    write_config(repinned.store, port, models_max)
    server = bootstrap.ensure_local_runtime(lm.config_mod.load_config())
    assert server is not None
    return server


def test_a_chat_that_needs_the_server_during_the_swap_gets_the_restored_one(repinned, client):
    """An on-demand boot in this process waits for the swap instead of starting the old build."""
    from hermes_cli.local_runtime import bootstrap
    from hermes_cli.web_routers import local_models as lm

    serve(repinned)
    write_config(repinned.store, 18777, 4)
    got = []
    chat = threading.Thread(target=lambda: got.append(bootstrap.ensure_local_runtime(lm.config_mod.load_config())))

    def ask():
        chat.start()
        chat.join(0.6)

    repinned.on_swap = ask
    result = update_engine(client)
    chat.join(10)

    assert result["status"] == "done", result
    assert repinned.events == [("start", 18555, 2), "download", "stop", "replace", ("start", 18555, 2)]
    assert got == [bootstrap.get_supervisor()]


def test_a_start_that_waited_out_a_turn_off_or_the_lock_starts_nothing(repinned, monkeypatch):
    from hermes_cli.local_runtime import bootstrap, supervisor
    from hermes_cli.web_routers import local_models as lm

    write_config(repinned.store, 18555, 2)
    lock, got = bootstrap._cross_process_boot_lock, []
    try_lock, waiting = bootstrap._try_lock_boot_fd, threading.Event()
    monkeypatch.setattr(bootstrap, "_try_lock_boot_fd", lambda fd: try_lock(fd) or waiting.set() or False)

    def start_while_locked(during):
        waiter = threading.Thread(target=lambda: got.append(
            bootstrap.ensure_local_runtime(lm.config_mod.load_config())))
        waiting.clear()
        with lock():
            waiter.start()
            assert waiting.wait(10)
            during(waiter)
        waiter.join(10)

    start_while_locked(lambda waiter: supervisor.state_path().with_suffix(".stop").write_text("off", encoding="utf-8"))
    monkeypatch.setattr(bootstrap, "_cross_process_boot_lock", functools.partial(lock, timeout_s=0.2))
    start_while_locked(lambda waiter: waiter.join(10))

    assert got == [None, None]
    assert repinned.events == []


@pytest.fixture
def real_servers(repinned, monkeypatch):
    """Servers are real processes run from the engine folder and recorded in the real state file."""
    from hermes_cli.local_runtime import supervisor

    def install_binary(digest):
        repinned.binary.unlink()  # a running copy keeps its own inode
        shutil.copy(shutil.which("sleep"), repinned.binary)
        record_engine_facts(repinned.store, repinned.version, digest)

    servers = []

    def start(self):
        self.proc = subprocess.Popen([self.binary, "60"])
        servers.append(self.proc)
        self._write_state()
        repinned.events.append(("start", self.port, self.models_max))

    def stop(self):
        self.proc.kill()
        self.proc.wait()
        repinned.events.append("stop")

    install_binary("b" * 64)
    repinned.publish = install_binary
    monkeypatch.setattr(supervisor.LlamaServerSupervisor, "start", start)
    monkeypatch.setattr(supervisor.LlamaServerSupervisor, "stop", stop)
    yield repinned
    for proc in servers:
        proc.kill()
        proc.wait()


# A second Hermes. "start": wants the server now. "booting": already holds the boot lock and gets its server up
# once the parent says that it met that lock.
OTHER_HERMES = """
import subprocess, sys
from hermes_cli.local_runtime import bootstrap, supervisor
servers, try_lock = [], bootstrap._try_lock_boot_fd
def reported_try(fd):
    if try_lock(fd):
        return True
    print("waiting", flush=True)
    bootstrap._try_lock_boot_fd = try_lock
    return False
bootstrap._try_lock_boot_fd = reported_try
def start(self):
    self.proc = subprocess.Popen([self.binary, "60"])
    servers.append(self.proc)
    self._write_state()
supervisor.LlamaServerSupervisor.start = start
supervisor.LlamaServerSupervisor.stop = lambda self: None
bootstrap._presets_stale = lambda: False
bootstrap._generate_presets = lambda *args, **kwargs: None
bootstrap._start_idle_sweeper = lambda *args: None
def boot():
    bootstrap.ensure_local_runtime({"local_runtime": {"enabled": True, "backend": "cpu", "port": 18777, "models_max": 4}})
if sys.argv[1] == "booting":
    with bootstrap._cross_process_boot_lock():
        print("ready", flush=True)
        sys.stdin.readline()
        boot()
else:
    print("ready", flush=True)
    boot()
print(len(servers), flush=True)
sys.stdin.read()
for proc in servers:
    proc.kill(); proc.wait()
"""


@contextlib.contextmanager
def other_hermes(role, home):
    proc = subprocess.Popen([sys.executable, "-c", OTHER_HERMES, role], env={**os.environ, "HERMES_HOME": str(home)},
                            cwd=Path(__file__).parents[2], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, encoding="utf-8")
    try:
        assert proc.stdout.readline().strip() == "ready"
        yield proc
    finally:
        proc.communicate(timeout=30)


@pytest.mark.platforms("posix")
def test_another_hermes_process_cannot_start_a_server_during_the_swap(real_servers, client):
    from hermes_cli.local_runtime import recovery

    serve(real_servers)
    with contextlib.ExitStack() as stack:
        others = []

        def on_swap():
            others.append(stack.enter_context(other_hermes("start", real_servers.store.parent)))
            others.append(others[0].stdout.readline().strip())  # it met the lock, or started its server

        real_servers.on_swap = on_swap
        result = update_engine(client)

        assert result["status"] == "done", result
        assert others[1] == "waiting"
        assert others[0].stdout.readline().strip() == "0"  # it looked again and found the restored server
        assert recovery.read_state()["base_url"] == "http://127.0.0.1:18555/v1"
        assert real_servers.events[-2:] == ["replace", ("start", 18555, 2)]


@pytest.mark.platforms("posix")
def test_a_server_another_hermes_was_starting_is_found_before_the_swap(real_servers, client, monkeypatch):
    """No server ran at the first check; the other process finishes its boot while we wait for the lock."""
    from agent.i18n import t
    from hermes_cli.local_runtime import bootstrap

    write_config(real_servers.store, 18555, 2)
    try_lock = bootstrap._try_lock_boot_fd
    with contextlib.ExitStack() as stack:
        others = []

        def reported_try(fd):
            if try_lock(fd):
                return True
            monkeypatch.setattr(bootstrap, "_try_lock_boot_fd", try_lock)
            others[0].stdin.write("we wait\n")
            others[0].stdin.flush()
            return False

        monkeypatch.setattr(bootstrap, "_try_lock_boot_fd", reported_try)
        real_servers.on_download = lambda: others.append(
            stack.enter_context(other_hermes("booting", real_servers.store.parent)))
        result = update_engine(client)

        assert result["status"] == "error", result
        assert result["error"] == t("local_models.engine_in_use")
        assert others[0].stdout.readline().strip() == "1"
        assert real_servers.events == ["download"]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("owner", ["this process", "nobody"])
def test_a_server_that_does_not_stop_keeps_its_engine(real_servers, client, monkeypatch, owner):
    """Its process is refused to us (higher rights) or too slow to exit: the folder stays as it is."""
    from agent.i18n import t
    from hermes_cli.local_runtime import bootstrap, recovery, supervisor
    from hermes_cli.web_routers import local_models as lm

    server = serve(real_servers)
    monkeypatch.setattr(lm, "_STOP_WAIT_S", 0.3, raising=False)
    monkeypatch.setattr(lm, "_router_request", lambda *args, **kwargs: {})  # it still answers
    monkeypatch.setattr(supervisor.LlamaServerSupervisor, "stop", lambda self: None)
    if owner == "nobody":
        monkeypatch.setattr(bootstrap, "_SUPERVISOR", None)
        monkeypatch.setattr(recovery, "_owner_is_dead", lambda state: True)
        monkeypatch.setattr(lm, "_server_in_target", lambda backend: {"backend": "cpu", "port": 18555, "models_max": 2})

        def denied(*args, **kwargs):
            raise psutil.AccessDenied()

        monkeypatch.setattr(supervisor.LlamaServerSupervisor, "_terminate_tree", staticmethod(denied))

    result = update_engine(client)

    assert result["status"] == "error", result
    assert result["error"] == t("local_models.stop_failed")
    assert real_servers.events == [("start", 18555, 2), "download"]  # neither replaced nor started twice
    assert server.proc.poll() is None
    assert lm.local_models_status()["update_available"]


@pytest.mark.parametrize("paused", [False, True])
@pytest.mark.parametrize("meanwhile", ["other settings", "off"])
def test_the_restart_for_new_drafts_follows_the_server_that_runs_by_then(
    repinned, client, monkeypatch, meanwhile, paused,
):
    from hermes_cli.local_runtime import bootstrap
    from hermes_cli.web_routers import local_models as lm

    serve(repinned)
    missing = ["draft"]
    monkeypatch.setattr(lm, "_missing_drafts", lambda tag: list(missing))

    def download(job, plan):
        lm._stop_server()
        if meanwhile == "other settings":
            serve(repinned, 18999, 4)
            write_config(repinned.store, 18777, 1)
        missing.clear()
        if paused:
            lm._RUNNING[job["job_id"]]["pause"].set()

    monkeypatch.setattr(lm, "_download_job", download)
    job_id = client.post("/api/local-models/runtime/install", json={}).json()["job_id"]
    if paused:
        assert test_local_download_jobs.poll(client, job_id)["status"] == "paused"
        assert client.post("/api/local-models/download/resume", json={"job_id": job_id}).json()["resumed"]
    result = test_local_download_jobs.poll(client, job_id, until=("done", "error"))

    assert result["status"] == "done", result
    after_swap = repinned.events[repinned.events.index("replace") + 1:]
    assert after_swap[:2] == [("start", 18555, 2), "stop"]
    if meanwhile == "off":
        assert "start" not in [event[0] for event in after_swap[2:]]
        assert bootstrap.get_supervisor() is None
    else:
        assert after_swap[2:] == [("start", 18999, 4), "stop", ("start", 18999, 4)]


@pytest.mark.platforms("posix")
def test_a_crashed_server_is_not_restarted_during_the_swap(real_servers, monkeypatch):
    from hermes_cli.local_runtime import bootstrap, supervisor

    server = serve(real_servers)
    monkeypatch.setattr(supervisor, "_RESTART_BACKOFF_S", (0,))
    spawned = []

    def spawn(self):
        spawned.append(self.port)
        self._stopping = True  # one restart is enough

    monkeypatch.setattr(supervisor.LlamaServerSupervisor, "_spawn", spawn)
    monkeypatch.setattr(supervisor.LlamaServerSupervisor, "_wait_health", lambda self, timeout: None)
    server.proc.kill()
    server.proc.wait()
    watchdog = threading.Thread(target=server._watch)
    with bootstrap._cross_process_boot_lock():
        watchdog.start()
        watchdog.join(0.6)
        assert spawned == []
    watchdog.join(10)
    assert spawned == [18555]


@pytest.mark.platforms("posix")
def test_a_crashed_server_another_hermes_replaced_does_not_block_later_starts(real_servers, monkeypatch):
    from hermes_cli.local_runtime import bootstrap, recovery, supervisor

    server = serve(real_servers)
    monkeypatch.setattr(supervisor, "_RESTART_BACKOFF_S", (0,))
    server.proc.kill()
    server.proc.wait()
    with other_hermes("start", real_servers.store.parent) as other:
        assert other.stdout.readline().strip() == "1"
        server._watch()  # its backoff is over
        assert bootstrap.get_supervisor() is None
        assert bootstrap.serving_engine() is None
        replacement = recovery.recorded_process(recovery.read_state())
        assert replacement is not None and replacement.status() != psutil.STATUS_ZOMBIE

    started = serve(real_servers)  # that Hermes is closed now
    assert started is not server
    assert started.proc.poll() is None


def crash(server):
    server.proc.kill()
    server.proc.wait()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("when", ["before the update", "during the download"])
def test_an_update_during_crash_backoff_sees_the_server_another_hermes_started(real_servers, client, when):
    """Our supervisor still waits to restart its dead server while another Hermes serves from the folder."""
    from agent.i18n import t
    from hermes_cli.local_runtime import recovery

    server = serve(real_servers)
    with contextlib.ExitStack() as stack:
        def replaced_by_another_hermes():
            crash(server)
            other = stack.enter_context(other_hermes("start", real_servers.store.parent))
            assert other.stdout.readline().strip() == "1"

        if when == "before the update":
            replaced_by_another_hermes()
        else:
            real_servers.on_download = replaced_by_another_hermes
        result = update_engine(client)

        assert result["status"] == "error", result
        assert result["error"] == t("local_models.engine_in_use")
        assert "replace" not in real_servers.events
        assert ("download" in real_servers.events) == (when == "during the download")
        state = recovery.read_state()
        assert state["base_url"] == "http://127.0.0.1:18777/v1"
        assert recovery.recorded_process(state).status() != psutil.STATUS_ZOMBIE


@pytest.mark.platforms("posix")
def test_nobody_takes_a_crashed_server_for_ours_once_another_hermes_serves(real_servers, client, monkeypatch):
    from hermes_cli.local_runtime import bootstrap, supervisor
    from hermes_cli.web_routers import local_models as lm

    monkeypatch.setattr(bootstrap, "_presets_stale", lambda: False)
    unloaded = []
    monkeypatch.setattr(lm, "_router_request", lambda endpoint, path, **kwargs: unloaded.append(endpoint["base_url"]))
    readers = {
        "start on demand": lambda: bootstrap.ensure_local_runtime(lm.config_mod.load_config()) is None,
        "serving engine": lambda: bootstrap.serving_engine() is None,
        "turn off": lambda: client.post("/api/local-models/server", json={"action": "stop"}).status_code == 409,
        "eject": lambda: client.post("/api/local-models/eject", json={"model_id": "mine"}).status_code == 200,
    }
    server = serve(real_servers)
    crash(server)
    assert bootstrap.get_supervisor() is server  # its watchdog may still restart it
    with other_hermes("start", real_servers.store.parent) as other:
        assert other.stdout.readline().strip() == "1"
        wrong = []
        for name, sees_the_other in readers.items():
            monkeypatch.setattr(bootstrap, "_SUPERVISOR", server)
            monkeypatch.setattr(bootstrap, "_SERVING_ENGINE", object())
            if not sees_the_other():
                wrong.append(name)
        assert wrong == []
        assert unloaded == ["http://127.0.0.1:18777/v1"]
        assert not supervisor.state_path().with_suffix(".stop").exists()


@pytest.mark.platforms("posix")
def test_an_update_does_not_wait_for_a_stranger_with_the_number_of_a_crashed_server(real_servers, client, monkeypatch):
    from hermes_cli.web_routers import local_models as lm

    server = serve(real_servers)
    monkeypatch.setattr(lm, "_STOP_WAIT_S", 0.3)
    crash(server)
    server.proc.pid = os.getpid()

    result = update_engine(client)

    assert result["status"] == "done", result
    assert real_servers.events == [("start", 18555, 2), "download", "stop", "replace", ("start", 18555, 2)]


def test_boot_uses_previous_pm_engine_without_installing(runtime_env, monkeypatch):
    from hermes_cli.local_runtime import bootstrap, endpoint, supervisor

    store, _ = runtime_env
    binary = record_engine(store, "10362")
    monkeypatch.setattr(bootstrap, "_SUPERVISOR", None)
    monkeypatch.setattr(endpoint, "_state_endpoint", lambda: None)
    monkeypatch.setattr(bootstrap, "_generate_presets", lambda *args, **kwargs: None)
    monkeypatch.setattr(bootstrap, "_start_idle_sweeper", lambda *args: None)

    def forbidden(*args, **kwargs):
        raise AssertionError("boot attempted a PM install")

    monkeypatch.setattr(pm, "ensure", forbidden)
    spawned = []

    def start(self):
        spawned.append(self.binary)

    monkeypatch.setattr(supervisor.LlamaServerSupervisor, "start", start)
    config = {"local_runtime": {"enabled": True, "backend": "cpu", "tag": "b99999"}}
    assert bootstrap.ensure_local_runtime(config, force=True) is not None
    assert spawned == [binary]
    monkeypatch.setattr(bootstrap, "_SUPERVISOR", None)
    binary.unlink()
    assert bootstrap.ensure_local_runtime(config, force=True) is None
    assert spawned == [binary]
