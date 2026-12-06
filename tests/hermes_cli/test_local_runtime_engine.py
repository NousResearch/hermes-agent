"""The built-in llama.cpp LocalEngine adapter and ``local_model_ids``."""

from pathlib import Path

import pytest

from agent import local_engine_registry as reg
from agent.local_engine import (
    EngineAvailability, EngineEndpoint, EngineModel, EngineStatus, EngineUnavailable, LocalEngine,
)
from hermes_cli.local_runtime import binaries, bootstrap, endpoint
from hermes_cli.local_runtime import engine as engine_mod
from hermes_cli.local_runtime.engine import LlamaCppEngine


class FakeEngine(LocalEngine):
    def __init__(self, name="fake", label="Fake", models=("m1",)):
        self._name, self._label, self._models = name, label, models

    @property
    def name(self):
        return self._name

    @property
    def display_name(self):
        return self._label

    def availability(self):
        return EngineAvailability(installed=True, version="1")

    def status(self):
        return EngineStatus(server_running=False)

    def list_models(self):
        return [EngineModel(id=m, display_name=m.upper()) for m in self._models]

    def ensure_ready(self, model_id, budget_s):
        return EngineEndpoint("http://127.0.0.1:9", "k")

    def load(self, model_id):
        return "loaded"

    def eject(self, model_id):
        return "ejected"

    def start(self):
        return "started"

    def stop(self):
        return "stopped"


class FakeSupervisor:
    def __init__(self, states):
        self._states, self.calls, self.models_timeouts = states, [], []

    def models(self, timeout_s=30):
        self.models_timeouts.append(timeout_s)
        return self._states

    def load_model(self, model_id):
        self.calls.append(("load", model_id))

    def unload_model(self, model_id):
        self.calls.append(("unload", model_id))


@pytest.fixture(autouse=True)
def _isolated_registry():
    reg._reset_for_tests()
    yield
    reg._reset_for_tests()


@pytest.fixture
def config(monkeypatch):
    cfg = {"local_runtime": {"enabled": True}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)
    return cfg


@pytest.fixture
def staged(monkeypatch, tmp_path):
    files = []
    for name, size in (("a.gguf", 10), ("b.gguf", 20)):
        f = tmp_path / name
        f.write_bytes(b"x" * size)
        files.append(f)
    monkeypatch.setattr(bootstrap, "staged_models", lambda: files)
    return files


def _patch_server(monkeypatch, supervisor=None, state=None):
    monkeypatch.setattr(bootstrap, "get_supervisor", lambda: supervisor)
    monkeypatch.setattr(endpoint, "_state_endpoint", lambda: state)


def test_identity():
    e = LlamaCppEngine()
    assert (e.name, e.display_name) == ("llamacpp", "llama.cpp")


def test_list_models_maps_router_states(monkeypatch, config, staged):
    _patch_server(monkeypatch, FakeSupervisor({"a": "loaded", "b": "sleeping"}))
    models = LlamaCppEngine().list_models()
    assert {m.id: m.state for m in models} == {"a": "loaded", "b": "unloaded"}
    assert {m.id: (m.display_name, m.size_bytes) for m in models} == {"a": ("a", 10), "b": ("b", 20)}


def test_list_models_state_when_server_down(monkeypatch, config, staged):
    _patch_server(monkeypatch)
    assert {m.state for m in LlamaCppEngine().list_models()} == {"not_running"}
    config["local_runtime"]["enabled"] = False
    assert {m.state for m in LlamaCppEngine().list_models()} == {"stopped"}


def test_list_models_survives_router_read_failure(monkeypatch, config, staged):
    class Broken(FakeSupervisor):
        def models(self, timeout_s=30):
            raise OSError("router gone")

    _patch_server(monkeypatch, Broken({}))
    assert {m.state for m in LlamaCppEngine().list_models()} == {"unloaded"}


def test_status(monkeypatch, config):
    _patch_server(monkeypatch)
    assert LlamaCppEngine().status() == EngineStatus(server_running=False, stopped=False)
    _patch_server(monkeypatch, state={"base_url": "u", "api_key": "k"})
    config["local_runtime"]["enabled"] = False
    assert LlamaCppEngine().status() == EngineStatus(server_running=True, stopped=True)
    _patch_server(monkeypatch, FakeSupervisor({}))
    assert LlamaCppEngine().status().server_running is True


def test_ensure_ready_returns_endpoint(monkeypatch, config):
    seen = {}

    def resolve(config=None, wait_for_boot_s=8.0):
        seen["wait"] = wait_for_boot_s
        return {"base_url": "http://127.0.0.1:18434/v1", "api_key": "key"}

    monkeypatch.setattr(endpoint, "resolve_llamacpp_endpoint", resolve)
    assert LlamaCppEngine().ensure_ready("a", 5) == EngineEndpoint("http://127.0.0.1:18434/v1", "key")
    assert seen["wait"] == 5
    LlamaCppEngine().ensure_ready("a", 60)
    assert seen["wait"] == 8


def test_ensure_ready_raises_when_off(monkeypatch, config):
    monkeypatch.setattr(endpoint, "resolve_llamacpp_endpoint", lambda **kw: None)
    config["local_runtime"]["enabled"] = False
    with pytest.raises(EngineUnavailable, match="turned off") as exc:
        LlamaCppEngine().ensure_ready("a", 5)
    assert str(exc.value) == engine_mod.SERVER_OFF_MESSAGE


def test_ensure_ready_raises_when_starting(monkeypatch, config):
    monkeypatch.setattr(endpoint, "resolve_llamacpp_endpoint", lambda **kw: None)
    with pytest.raises(EngineUnavailable, match="isn't running") as exc:
        LlamaCppEngine().ensure_ready("a", 5)
    assert str(exc.value) == engine_mod.SERVER_STARTING_MESSAGE


def test_ensure_ready_resolver_exception_is_unavailable(monkeypatch, config):
    def boom(**kw):
        raise RuntimeError("x")

    monkeypatch.setattr(endpoint, "resolve_llamacpp_endpoint", boom)
    with pytest.raises(EngineUnavailable):
        LlamaCppEngine().ensure_ready("a", 5)


def test_load_and_eject_go_through_supervisor(monkeypatch, config):
    sup = FakeSupervisor({})
    _patch_server(monkeypatch, sup)
    e = LlamaCppEngine()
    e.load("a")
    e.eject("a")
    assert sup.calls == [("load", "a"), ("unload", "a")]


def test_load_without_supervisor_is_unavailable(monkeypatch, config):
    _patch_server(monkeypatch)
    with pytest.raises(EngineUnavailable):
        LlamaCppEngine().load("a")


def test_start_enables_then_boots(monkeypatch):
    saved, boots = [], []
    cfg = {"local_runtime": {"enabled": False}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)
    monkeypatch.setattr("hermes_cli.config.save_config", lambda c: saved.append(dict(c["local_runtime"])))
    monkeypatch.setattr(bootstrap, "ensure_local_runtime",
                        lambda c, force=False: boots.append((c["local_runtime"]["enabled"], force)) or object())
    LlamaCppEngine().start()
    assert saved == [{"enabled": True}] and boots == [(True, True)]


def test_start_failure_raises(monkeypatch):
    cfg = {"local_runtime": {}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)
    monkeypatch.setattr("hermes_cli.config.save_config", lambda c: None)
    monkeypatch.setattr(bootstrap, "ensure_local_runtime", lambda c, force=False: None)
    _patch_server(monkeypatch)
    with pytest.raises(EngineUnavailable):
        LlamaCppEngine().start()


def test_stop_shuts_down_then_disables(monkeypatch):
    order = []
    cfg = {"local_runtime": {"enabled": True}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)
    monkeypatch.setattr("hermes_cli.config.save_config",
                        lambda c: order.append(("save", c["local_runtime"]["enabled"])))
    monkeypatch.setattr(bootstrap, "shutdown_local_runtime", lambda: order.append("shutdown"))
    _patch_server(monkeypatch, FakeSupervisor({}))
    LlamaCppEngine().stop()
    assert order == ["shutdown", ("save", False)]


def test_current_endpoint(monkeypatch):
    _patch_server(monkeypatch)
    assert LlamaCppEngine().current_endpoint() is None
    _patch_server(monkeypatch, state={"base_url": "http://127.0.0.1:1/v1", "api_key": "k"})
    assert LlamaCppEngine().current_endpoint() == EngineEndpoint("http://127.0.0.1:1/v1", "k")


def test_loaded_vram_mib_is_none():
    assert LlamaCppEngine().loaded_vram_mib() is None


def test_availability_installed(monkeypatch, config):
    eng = binaries.Engine(backend="cuda", tag="b100", binary=Path("llama-server"))
    monkeypatch.setattr(binaries, "installed_engine", lambda backend="auto", allow_outdated=True: eng)
    monkeypatch.setattr(binaries, "pinned_tag", lambda backend: "b101")
    assert LlamaCppEngine().availability() == EngineAvailability(installed=True, version="b100", update_available=True)
    monkeypatch.setattr(binaries, "pinned_tag", lambda backend: "b100")
    assert LlamaCppEngine().availability().update_available is False


def test_availability_not_installed_carries_reason(monkeypatch, config):
    monkeypatch.setattr(binaries, "installed_engine", lambda backend="auto", allow_outdated=True: None)
    monkeypatch.setattr(binaries, "resolve_backend", lambda requested="auto": "cuda")
    monkeypatch.setattr(binaries, "unavailable_reason", lambda backend: "cuda is not pinned")
    avail = LlamaCppEngine().availability()
    assert avail == EngineAvailability(installed=False, reason="cuda is not pinned")
    assert LlamaCppEngine().is_available() is False


def test_availability_unresolvable_backend(monkeypatch, config):
    monkeypatch.setattr(binaries, "installed_engine", lambda backend="auto", allow_outdated=True: None)

    def boom(requested="auto"):
        raise binaries.BinaryResolutionError("no backend for this target")

    monkeypatch.setattr(binaries, "resolve_backend", boom)
    assert LlamaCppEngine().availability() == EngineAvailability(installed=False, reason="no backend for this target")


def test_builtin_registers_through_registry():
    assert isinstance(reg.get_engine("llamacpp"), LlamaCppEngine)


def test_local_model_ids_qualifies_plugin_engines(monkeypatch, config):
    reg._ensure_builtin()
    reg._registry.register(FakeEngine("strata", models=("q",)))
    monkeypatch.setattr(LlamaCppEngine, "is_available", lambda self: True)
    monkeypatch.setattr(LlamaCppEngine, "list_models",
                        lambda self: [EngineModel(id="a", display_name="a")])
    assert reg.local_model_ids() == ["a", "strata:q"]


def test_local_model_ids_skips_unavailable_and_broken_engines(monkeypatch):
    class Broken(FakeEngine):
        def list_models(self):
            raise RuntimeError("boom")

    class Down(FakeEngine):
        def availability(self):
            return EngineAvailability(installed=False)

    reg._ensure_builtin()
    reg._registry.register(Broken("broken", models=("x",)))
    reg._registry.register(Down("down", models=("y",)))
    reg._registry.register(FakeEngine("fine", models=("z",)))
    monkeypatch.setattr(LlamaCppEngine, "is_available", lambda self: True)
    monkeypatch.setattr(LlamaCppEngine, "list_models", lambda self: [EngineModel(id="a", display_name="a")])
    assert reg.local_model_ids() == ["a", "fine:z"]


def test_list_models_reads_router_with_short_timeout(monkeypatch, config, staged):
    sup = FakeSupervisor({"a": "loaded"})
    _patch_server(monkeypatch, sup)
    LlamaCppEngine().list_models()
    assert sup.models_timeouts == [3]


def test_list_models_reads_external_router_states(monkeypatch, config, staged):
    _patch_server(monkeypatch, state={"base_url": "http://127.0.0.1:1/v1", "api_key": "k"})
    monkeypatch.setattr(endpoint, "managed_root", lambda: ("http://127.0.0.1:1", "k"))
    calls = []

    def get_json(base, api_key, route, timeout_s):
        calls.append((base, api_key, route, timeout_s))
        return {"data": [{"id": "a", "status": {"value": "loaded"}}, {"id": "b", "status": {"value": "loading"}}]}

    monkeypatch.setattr(endpoint, "managed_get_json", get_json)
    assert {m.id: m.state for m in LlamaCppEngine().list_models()} == {"a": "loaded", "b": "loading"}
    assert calls == [("http://127.0.0.1:1", "k", "/models", 3)]


def test_list_models_external_router_without_managed_root(monkeypatch, config, staged):
    _patch_server(monkeypatch, state={"base_url": "http://127.0.0.1:1/v1", "api_key": "k"})
    monkeypatch.setattr(endpoint, "managed_root", lambda: None)
    assert {m.state for m in LlamaCppEngine().list_models()} == {"unloaded"}


def test_list_models_external_router_read_failure_degrades(monkeypatch, config, staged):
    _patch_server(monkeypatch, state={"base_url": "http://127.0.0.1:1/v1", "api_key": "k"})
    monkeypatch.setattr(endpoint, "managed_root", lambda: ("http://127.0.0.1:1", "k"))

    def boom(*a, **kw):
        raise OSError("timed out")

    monkeypatch.setattr(endpoint, "managed_get_json", boom)
    assert {m.state for m in LlamaCppEngine().list_models()} == {"unloaded"}


def test_list_models_size_is_none_when_stat_fails(monkeypatch, config, tmp_path):
    gone = tmp_path / "gone.gguf"  # never created: stat raises FileNotFoundError (an OSError)
    monkeypatch.setattr(bootstrap, "staged_models", lambda: [gone])
    _patch_server(monkeypatch)
    [model] = LlamaCppEngine().list_models()
    assert (model.id, model.size_bytes) == ("gone", None)


def _stop_harness(monkeypatch, *, supervisor, state):
    order = []
    cfg = {"local_runtime": {"enabled": True}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)
    monkeypatch.setattr("hermes_cli.config.save_config",
                        lambda c: order.append(("save", c["local_runtime"]["enabled"])))
    monkeypatch.setattr(bootstrap, "shutdown_local_runtime", lambda: order.append("shutdown"))
    _patch_server(monkeypatch, supervisor, state)
    return order


def test_stop_foreign_server_stops_recorded_orphan_then_disables(monkeypatch):
    from hermes_cli.local_runtime import recovery

    order = _stop_harness(monkeypatch, supervisor=None, state={"base_url": "u", "api_key": "k"})
    monkeypatch.setattr(recovery, "stop_recorded_orphan", lambda: order.append("orphan") or True)
    LlamaCppEngine().stop()
    assert order == ["orphan", ("save", False)]


def test_stop_foreign_server_refusal_raises_and_keeps_enabled(monkeypatch):
    from hermes_cli.local_runtime import recovery

    order = _stop_harness(monkeypatch, supervisor=None, state={"base_url": "u", "api_key": "k"})
    monkeypatch.setattr(recovery, "stop_recorded_orphan", lambda: order.append("orphan") or False)
    with pytest.raises(EngineUnavailable, match="Another Hermes process owns this server"):
        LlamaCppEngine().stop()
    assert order == ["orphan"]


def test_stop_with_nothing_running_only_disables(monkeypatch):
    order = _stop_harness(monkeypatch, supervisor=None, state=None)
    LlamaCppEngine().stop()
    assert order == [("save", False)]


def test_start_accepts_server_owned_by_another_process(monkeypatch):
    saved = []
    cfg = {"local_runtime": {}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)
    monkeypatch.setattr("hermes_cli.config.save_config", lambda c: saved.append(c["local_runtime"]["enabled"]))
    monkeypatch.setattr(bootstrap, "ensure_local_runtime", lambda c, force=False: None)
    _patch_server(monkeypatch, state={"base_url": "u", "api_key": "k"})
    assert LlamaCppEngine().start()
    assert saved == [True]


def test_availability_update_false_when_pin_missing(monkeypatch, config):
    eng = binaries.Engine(backend="cuda", tag="b100", binary=Path("llama-server"))
    monkeypatch.setattr(binaries, "installed_engine", lambda backend="auto", allow_outdated=True: eng)

    def no_pin(backend):
        raise binaries.BinaryResolutionError("no PM version pin")

    monkeypatch.setattr(binaries, "pinned_tag", no_pin)
    assert LlamaCppEngine().availability() == EngineAvailability(installed=True, version="b100", update_available=False)
