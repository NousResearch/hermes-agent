import pytest

from agent import local_engine_registry as reg
from agent.local_engine import EngineAvailability, EngineEndpoint, EngineModel, EngineStatus, LocalEngine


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


@pytest.fixture(autouse=True)
def _isolated_registry():
    reg._reset_for_tests()
    yield
    reg._reset_for_tests()


def test_defaults_for_optional_methods():
    e = FakeEngine()
    assert e.add_model_form() is None and e.capabilities("m1") == {} and e.loaded_vram_mib() is None
    assert e.current_endpoint() is None
    assert e.is_available() is True
    with pytest.raises(NotImplementedError):
        e.add_model({})
    with pytest.raises(NotImplementedError):
        e.remove_model("m1")


def test_split_and_qualify_only_for_registered_engines():
    reg.register_provider(FakeEngine("strata"))
    assert reg.split_model_id("strata:qwen4") == ("strata", "qwen4")
    assert reg.split_model_id("other:thing") == ("llamacpp", "other:thing")
    assert reg.split_model_id("Qwen3.8-27B") == ("llamacpp", "Qwen3.8-27B")
    assert reg.qualify("strata", "qwen4") == "strata:qwen4"
    assert reg.qualify("llamacpp", "Qwen3.8-27B") == "Qwen3.8-27B"


def test_known_engine_names_spans_every_profile_scope(tmp_path):
    reg.register_provider(FakeEngine("alpha"))
    reg.register_provider(FakeEngine("beta"), scope=str(tmp_path / "other"))
    assert reg.known_engine_names() == {"alpha", "beta"}
    assert [e.name for e in reg.plugin_engines()] == ["alpha"]  # this profile still sees only its own


def test_known_engine_names_never_registers_llamacpp():
    assert reg.known_engine_names() == set()
    assert reg.snapshot_registration("llamacpp") is None


def test_engines_order_and_lookup():
    reg.register_provider(FakeEngine("zeta", "Zeta"))
    reg.register_provider(FakeEngine("alpha", "Alpha"))
    names = [e.name for e in reg.engines()]
    assert names[0] == "llamacpp"
    assert names.index("alpha") < names.index("zeta")
    assert reg.get_engine("ALPHA").name == "alpha"
    assert reg.get_engine("llamacpp") is reg.engines()[0]


@pytest.mark.parametrize("name", [
    "custom", "local", "openrouter", "ollama", "vllm", "lmstudio", "lm-studio", "llama-cpp",  # the brief's list
    "anthropic", "claude", "nous", "deepseek", "kimi", "openai",  # registry ids and their aliases
])
def test_provider_ids_and_aliases_are_not_engine_names(name):
    """``<engine>:<model>`` ids must never parse as ``<provider>:<model>`` (``/model``, aux alias tables)."""
    with pytest.raises(ValueError, match="provider"):
        reg.validate_plugin_engine(FakeEngine(name))


def test_a_provider_name_is_only_reserved_for_plugins():
    assert reg.validate_name("ollama") == "ollama"  # the plain syntax check still answers


def test_invalid_and_reserved_names_rejected():
    with pytest.raises(ValueError):
        reg.validate_name("Bad Name")
    with pytest.raises(ValueError):
        reg.validate_name("llamacpp", plugin=True)
    assert reg.validate_name(" Strata ") == "strata"
    with pytest.raises(ValueError):
        reg.validate_plugin_engine(FakeEngine("llamacpp"))
    reg.validate_plugin_engine(FakeEngine("strata"))


class _Down(FakeEngine):
    def availability(self):
        return EngineAvailability(installed=False)


class _Broken(FakeEngine):
    def list_models(self):
        raise RuntimeError("boom")


class _RaisingAvailability(FakeEngine):
    def availability(self):
        raise RuntimeError("boom")


def test_plugin_model_ids_excludes_llamacpp_and_skips_unavailable(monkeypatch):
    from hermes_cli.local_runtime.engine import LlamaCppEngine

    llama_reads = []
    monkeypatch.setattr(LlamaCppEngine, "list_models", lambda self: llama_reads.append(1) or [])
    monkeypatch.setattr(LlamaCppEngine, "is_available", lambda self: True)
    reg.register_provider(FakeEngine("strata", "Strata", models=("q", "r")))
    reg.register_provider(_Down("down", "Down", models=("y",)))
    reg.register_provider(_RaisingAvailability("shaky", "Shaky", models=("w",)))
    assert reg.plugin_model_ids() == ["strata:q", "strata:r"]
    assert llama_reads == []


def test_plugin_model_ids_survives_a_raising_engine():
    reg.register_provider(_Broken("broken", "Broken", models=("x",)))
    reg.register_provider(FakeEngine("fine", "Fine", models=("z",)))
    assert reg.plugin_model_ids() == ["fine:z"]


def test_engine_model_ids_reads_only_the_named_engine():
    reg.register_provider(_Broken("broken", "Broken", models=("x",)))
    reg.register_provider(FakeEngine("fine", "Fine", models=("z",)))
    assert reg.engine_model_ids("fine") == ["fine:z"]
    assert reg.engine_model_ids("broken") == []
    assert reg.engine_model_ids("nope") == []
