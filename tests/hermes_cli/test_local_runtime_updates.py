"""Engine updates read PM pins; boot retains installed bytes without downloading."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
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
    from hermes_cli.local_runtime import bootstrap, supervisor

    store, lock = runtime_env
    version = lock.version("llamacpp-cpu")
    store.parent.mkdir(parents=True, exist_ok=True)
    binary = record_engine(store, version)
    bootstrap.models_dir().mkdir(parents=True, exist_ok=True)
    (bootstrap.models_dir() / "mine.gguf").write_bytes(b"GGUF")
    env = SimpleNamespace(binary=binary, version=version, store=store, events=[], up=[], start_error=None,
                          install_error=None)

    def start(self):
        if env.start_error:
            raise env.start_error
        env.up.append(self.binary.parent)
        env.events.append(("start", self.port, self.models_max))

    def stop(self):
        env.up.clear()
        env.events.append("stop")

    def windows_install(name, *, progress, **kwargs):
        env.events.append("download")
        progress("download", 0, 0, "")
        progress("verify", 0, 0, "")
        if binary.parent in env.up:
            raise pm.InstallError(name, "install failed: [WinError 32] The process cannot access the file")
        if env.install_error:
            raise pm.InstallError(name, env.install_error)
        record_engine(store, version, "a" * 64)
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
    assert "_served" not in result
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
