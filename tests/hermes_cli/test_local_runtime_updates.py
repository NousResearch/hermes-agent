"""Engine updates read PM pins; boot retains installed bytes without downloading."""

from __future__ import annotations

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
    Facts(store / "facts.json").record(package.name, version, entry.name, {}, store,
                                       target=target, artifacts=[digest], digest=tree_digest(entry))
    return binary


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


@pytest.mark.parametrize("install_fails", [False, True], ids=["installed", "install-failed"])
def test_a_rebuilt_engine_of_the_same_version_is_not_replaced_under_its_running_server(
    runtime_env, client, monkeypatch, install_fails,
):
    """The pin's archives changed (signed copies) but not its version, so PM moves the folder the
    server runs from. Windows refuses that while the server is up (#178198)."""
    from hermes_cli.local_runtime import bootstrap, supervisor
    from hermes_cli.web_routers import local_models as lm

    store, lock = runtime_env
    version = lock.version("llamacpp-cpu")
    store.parent.mkdir(parents=True, exist_ok=True)
    (store.parent / "config.yaml").write_text("local_runtime:\n  backend: cpu\n  enabled: true\n", encoding="utf-8")
    entry = record_engine(store, version).parent  # the same version from the archives of the old pin
    bootstrap.models_dir().mkdir(parents=True, exist_ok=True)
    (bootstrap.models_dir() / "mine.gguf").write_bytes(b"GGUF")
    up, events = [], []

    def stop(self):
        up.clear()
        events.append("stop")

    monkeypatch.setattr(bootstrap, "_SUPERVISOR", None)
    monkeypatch.setattr(bootstrap, "_SERVING_ENGINE", None)
    monkeypatch.setattr(bootstrap, "_generate_presets", lambda *args, **kwargs: None)
    monkeypatch.setattr(bootstrap, "_start_idle_sweeper", lambda *args: None)
    monkeypatch.setattr(supervisor.LlamaServerSupervisor, "start",
                        lambda self: (up.append(self.binary.parent), events.append("start")))
    monkeypatch.setattr(supervisor.LlamaServerSupervisor, "stop", stop)

    def windows_install(name, *, progress, **kwargs):
        progress("download", 0, 0, "")
        assert up == [entry], "the server must serve through the download"
        progress("verify", 0, 0, "")
        if entry in up:
            raise pm.InstallError(name, "install failed: [WinError 32] The process cannot access the file")
        if install_fails:
            raise pm.InstallError(name, "staged entry failed verification")
        record_engine(store, version, "a" * 64)
        events.append("replace")

    monkeypatch.setattr(pm, "ensure", windows_install)
    assert bootstrap.ensure_local_runtime(lm.config_mod.load_config()) is not None
    assert lm.local_models_status()["update_available"]

    job = client.post("/api/local-models/runtime/install", json={}).json()
    result = test_local_download_jobs.poll(client, job["job_id"], until=("done", "error"))

    assert up == [entry]  # serving again either way
    if install_fails:
        assert "failed verification" in result["error"]
        assert events == ["start", "stop", "start"]
    else:
        assert result["status"] == "done", result
        assert events == ["start", "stop", "replace", "start"]
        assert not lm.local_models_status()["update_available"]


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
