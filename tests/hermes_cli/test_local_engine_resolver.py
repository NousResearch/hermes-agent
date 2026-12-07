"""A model qualified with a registered local engine resolves through that engine, not server.json."""

import threading
from collections import OrderedDict

import pytest

from agent import local_engine_gpu as gpu
from agent.local_engine import EngineBusy, EngineModel, EngineUnavailable
from hermes_cli.local_runtime.engine import LlamaCppEngine
from hermes_cli.runtime_provider import resolve_runtime_provider
from hermes_cli.runtime_provider_custom import LocalRuntimeUnavailableError
from tests._fixtures.local_engine import FakeEngine


@pytest.fixture
def engine(hermes_home, register_local_engine):
    hermes_home.write_config({"model": {"provider": "llamacpp", "default": "strata:q"}})
    return register_local_engine(FakeEngine())


def test_engine_model_resolves_through_engine(engine):
    rt = resolve_runtime_provider(requested="llamacpp", target_model="strata:q")
    assert rt["provider"] == "custom" and rt["source"] == "local-runtime"
    assert rt["base_url"] == "http://127.0.0.1:9" and rt["api_key"] == "k" and rt["local_engine"] == "strata"
    assert rt["requested_provider"] == "llamacpp"
    assert engine.calls == [("q", 20.0)]


def test_default_model_used_when_no_target(engine):
    assert resolve_runtime_provider(requested="llamacpp")["local_engine"] == "strata"
    assert engine.calls == [("q", 20.0)]


def test_empty_engine_key_falls_back_and_explicit_key_wins(engine):
    engine._api_key = ""
    assert resolve_runtime_provider(requested="llamacpp", target_model="strata:q")["api_key"] == "no-key-required"
    rt = resolve_runtime_provider(requested="llamacpp", target_model="strata:q", explicit_api_key="mine")
    assert rt["api_key"] == "mine"


def test_engine_unavailable_maps_to_local_runtime_error(engine):
    engine.error = EngineUnavailable("Strata is stopped — Start it in Local Models")
    with pytest.raises(LocalRuntimeUnavailableError, match="Strata is stopped") as ei:
        resolve_runtime_provider(requested="llamacpp", target_model="strata:q")
    assert ei.value.error_code == "local_runtime_unavailable" and ei.value.retryable is False


def test_engine_busy_is_retryable(engine):
    engine.error = EngineBusy("Strata is loading q")
    with pytest.raises(LocalRuntimeUnavailableError, match="loading q") as ei:
        resolve_runtime_provider(requested="llamacpp", target_model="strata:q")
    assert ei.value.retryable is True


def test_engine_registered_only_in_another_profile_is_a_typed_error(hermes_home, register_local_engine, tmp_path):
    """The engine plugin is enabled in another profile of this process but not this one: ``strata:q``
    must not fall into the llama.cpp path."""
    from agent import local_engine_registry as reg

    hermes_home.write_config({"model": {"provider": "llamacpp", "default": "strata:q"}})
    reg.register_provider(FakeEngine(), scope=str(tmp_path / "other-profile"))
    with pytest.raises(LocalRuntimeUnavailableError, match="'strata' isn't installed or enabled") as ei:
        resolve_runtime_provider(requested="llamacpp", target_model="strata:q")
    assert ei.value.retryable is False


@pytest.mark.parametrize("model", ["qwen3:8b", "gemma3:27b", "strata:q"])
def test_external_server_alias_with_a_colon_keeps_llamacpp_path(hermes_home, register_local_engine, monkeypatch, model):
    """No plugin engine registered anywhere: an Ollama-style alias served by the user's own llama-server
    (or llama-swap) is llama.cpp's, as before engines existed."""
    hermes_home.write_config({"model": {"provider": "llamacpp", "default": model}})
    monkeypatch.setattr("hermes_cli.local_runtime.endpoint.resolve_llamacpp_endpoint",
                        lambda config=None, **kw: {"base_url": "http://127.0.0.1:8080/v1", "api_key": ""})
    rt = resolve_runtime_provider(requested="llamacpp", target_model=model)
    assert "local_engine" not in rt and rt["base_url"] == "http://127.0.0.1:8080/v1"


def test_staged_llamacpp_id_with_a_colon_keeps_llamacpp_path(hermes_home, monkeypatch):
    monkeypatch.setattr("hermes_cli.local_runtime.bootstrap.staged_model_ids", lambda: ["gemma:2b"])
    monkeypatch.setattr("hermes_cli.local_runtime.endpoint.resolve_llamacpp_endpoint",
                        lambda config=None: {"base_url": "http://127.0.0.1:18434/v1", "api_key": "sk"})
    rt = resolve_runtime_provider(requested="llamacpp", target_model="gemma:2b")
    assert "local_engine" not in rt and rt["base_url"] == "http://127.0.0.1:18434/v1"


def test_bare_model_keeps_llamacpp_path(engine, monkeypatch):
    monkeypatch.setattr("hermes_cli.local_runtime.endpoint.resolve_llamacpp_endpoint",
                        lambda config=None: {"base_url": "http://127.0.0.1:18434/v1", "api_key": "sk"})
    rt = resolve_runtime_provider(requested="llamacpp", target_model="Qwen3.8")
    assert "local_engine" not in rt and rt["base_url"] == "http://127.0.0.1:18434/v1" and rt["api_key"] == "sk"
    assert engine.calls == []



# --- GPU sharing: the llama.cpp branch makes room only when a plugin engine holds a loaded model ---

_LLAMA_ENDPOINT = {"base_url": "http://127.0.0.1:18434/v1", "api_key": "sk"}


@pytest.fixture
def llamacpp(hermes_home, monkeypatch):
    """A running llama.cpp server with one 4 GiB staged model ``gemma``; ``state`` is scriptable and
    every ``list_models`` call is recorded."""
    hermes_home.write_config({"model": {"provider": "llamacpp", "default": "gemma"}})
    monkeypatch.setattr("hermes_cli.local_runtime.endpoint.resolve_llamacpp_endpoint",
                        lambda config=None, **kw: _LLAMA_ENDPOINT)
    monkeypatch.setattr(gpu, "_last_used", OrderedDict())

    class Llama:
        state, size, listed = "unloaded", 4 * 2**30, 0

    def list_models(self):
        Llama.listed += 1
        return [EngineModel(id="gemma", display_name="gemma", state=Llama.state, size_bytes=Llama.size)]

    monkeypatch.setattr(LlamaCppEngine, "list_models", list_models)
    return Llama


def _holding(register_local_engine, state="loaded"):
    return register_local_engine(FakeEngine(models=[EngineModel(id="q", display_name="Q", state=state)]))


def test_llamacpp_only_install_never_lists_engines(llamacpp, monkeypatch):
    """No plugin engine registered: today's path, with no engine listing and no VRAM probe."""
    monkeypatch.setattr(gpu, "_free_vram_mib", lambda: pytest.fail("VRAM probed"))
    rt = resolve_runtime_provider(requested="llamacpp")
    assert rt["base_url"] == _LLAMA_ENDPOINT["base_url"]
    assert llamacpp.listed == 0


def test_loaded_plugin_model_is_ejected_for_an_unloaded_llamacpp_model(llamacpp, register_local_engine, monkeypatch):
    engine = _holding(register_local_engine)
    asked = []
    monkeypatch.setattr(gpu, "_free_vram_mib", lambda: asked.append(1) or (0 if not engine.ejected else 10**6))
    rt = resolve_runtime_provider(requested="llamacpp")
    assert rt["base_url"] == _LLAMA_ENDPOINT["base_url"]
    assert engine.ejected == ["q"]


def test_need_is_the_staged_size_plus_ten_percent(llamacpp, register_local_engine, monkeypatch):
    _holding(register_local_engine)
    needs = []
    monkeypatch.setattr("hermes_cli.runtime_provider_custom.make_room",
                        lambda requester, need_mib: needs.append((requester, need_mib)) or [])
    resolve_runtime_provider(requested="llamacpp")
    assert needs == [("llamacpp", 4506)]  # ceil(4096 * 1.1)


@pytest.mark.parametrize("scenario", ["llamacpp-loaded", "plugin-idle", "size-unknown"])
def test_no_room_is_made_when_nothing_needs_it(llamacpp, register_local_engine, monkeypatch, scenario):
    engine = _holding(register_local_engine, state="unloaded" if scenario == "plugin-idle" else "loaded")
    if scenario == "llamacpp-loaded":
        llamacpp.state = "loaded"
    if scenario == "size-unknown":
        llamacpp.size = None
    monkeypatch.setattr(gpu, "_free_vram_mib", lambda: pytest.fail("VRAM probed"))
    resolve_runtime_provider(requested="llamacpp")
    assert engine.ejected == []


def test_share_gpu_off_never_ejects(llamacpp, register_local_engine, hermes_home):
    engine = _holding(register_local_engine)
    hermes_home.write_config({"local_runtime": {"share_gpu": "off"}})
    resolve_runtime_provider(requested="llamacpp")
    assert engine.ejected == [] and engine.list_calls == 0


def test_a_failing_make_room_never_fails_the_turn(llamacpp, register_local_engine, monkeypatch, caplog):
    _holding(register_local_engine)

    def boom(requester, need_mib):
        raise RuntimeError("nvml exploded")

    monkeypatch.setattr("hermes_cli.runtime_provider_custom.make_room", boom)
    rt = resolve_runtime_provider(requested="llamacpp")
    assert rt["base_url"] == _LLAMA_ENDPOINT["base_url"]
    assert "making GPU room for gemma failed" in caplog.text


def test_resolving_marks_models_as_used_for_lru(llamacpp, engine):
    resolve_runtime_provider(requested="llamacpp", target_model="strata:q")
    resolve_runtime_provider(requested="llamacpp", target_model="gemma")
    assert list(gpu._last_used) == ["strata:q", "gemma"]


def test_local_provider_resolves_for_a_plugin_only_machine(hermes_home, register_local_engine, monkeypatch):
    """Every engine's default is persisted under provider ``llamacpp``; with no GGUF and no llama server
    the id must still resolve when a plugin engine is available, without listing its models."""
    from agent.local_engine import EngineAvailability
    from hermes_cli import providers
    from hermes_cli.local_runtime import endpoint

    monkeypatch.setattr(endpoint, "resolve_llamacpp_endpoint", lambda *a, **k: None)
    assert providers._llamacpp_pdef() is None

    engine = register_local_engine(FakeEngine())
    pdef = providers._llamacpp_pdef()
    assert pdef is not None and pdef.id == "llamacpp"
    assert providers.resolve_provider_full("llamacpp") is not None
    assert engine.list_calls == 0

    engine.availability = lambda: EngineAvailability(installed=False)
    assert providers._llamacpp_pdef() is None


def test_a_broken_plugin_engine_never_breaks_provider_resolution(hermes_home, monkeypatch):
    """The plugin check runs inside every provider resolution: a registry failure answers "no plugin
    engine", it never raises."""
    from hermes_cli import providers
    from hermes_cli.local_runtime import endpoint

    monkeypatch.setattr(endpoint, "resolve_llamacpp_endpoint", lambda *a, **k: None)

    def broken():
        raise RuntimeError("bad display_name")

    monkeypatch.setattr(providers, "plugin_engines", broken)
    assert providers._has_available_plugin_engine() is False
    assert providers._llamacpp_pdef() is None


# --- Load on a llama.cpp model (Local Models → Load, the engines load route) makes room the same way ---

def _recording_load(monkeypatch):
    order = []

    class Supervisor:
        def load_model(self, model_id):
            order.append(("load", model_id))

    monkeypatch.setattr(LlamaCppEngine, "_supervisor", lambda self: Supervisor())
    monkeypatch.setattr("hermes_cli.runtime_provider_custom.make_room",
                        lambda requester, need_mib: order.append(("make_room", requester, need_mib)) or [])
    return order


def test_loading_a_llamacpp_model_makes_room_first(llamacpp, register_local_engine, monkeypatch):
    _holding(register_local_engine)
    order = _recording_load(monkeypatch)
    LlamaCppEngine().load("gemma")
    assert order == [("make_room", "llamacpp", 4506), ("load", "gemma")]


@pytest.mark.parametrize("scenario", ["llamacpp-only", "plugin-idle", "share-gpu-off"])
def test_loading_makes_no_room_when_nothing_needs_it(llamacpp, register_local_engine, hermes_home, monkeypatch,
                                                     scenario):
    if scenario != "llamacpp-only":
        _holding(register_local_engine, state="unloaded" if scenario == "plugin-idle" else "loaded")
    if scenario == "share-gpu-off":
        hermes_home.write_config({"local_runtime": {"share_gpu": "off"}})
    order = _recording_load(monkeypatch)
    LlamaCppEngine().load("gemma")
    assert order == [("load", "gemma")]
    if scenario == "llamacpp-only":
        assert llamacpp.listed == 0  # a llama.cpp-only install never lists engines on load


def test_an_engine_that_hangs_past_its_budget_is_a_typed_error(engine, monkeypatch):
    import agent.local_engine_call as call
    import hermes_cli.runtime_provider_custom as custom

    monkeypatch.setattr(custom, "_ENGINE_READY_BUDGET_S", 0.05)
    monkeypatch.setattr(call, "READY_GRACE_S", 0.05)
    release = threading.Event()
    engine.ensure_ready = lambda model_id, budget_s: release.wait(10)
    try:
        with pytest.raises(LocalRuntimeUnavailableError, match="did not answer") as ei:
            resolve_runtime_provider(requested="llamacpp", target_model="strata:q")
    finally:
        release.set()
    assert ei.value.retryable is False
