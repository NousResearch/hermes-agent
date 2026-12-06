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


def test_engines_order_and_lookup():
    reg.register_provider(FakeEngine("zeta", "Zeta"))
    reg.register_provider(FakeEngine("alpha", "Alpha"))
    names = [e.name for e in reg.engines()]
    assert names[0] == "llamacpp"
    assert names.index("alpha") < names.index("zeta")
    assert reg.get_engine("ALPHA").name == "alpha"
    assert reg.get_engine("llamacpp") is reg.engines()[0]


def test_invalid_and_reserved_names_rejected():
    with pytest.raises(ValueError):
        reg.validate_name("Bad Name")
    with pytest.raises(ValueError):
        reg.validate_name("llamacpp", plugin=True)
    assert reg.validate_name(" Strata ") == "strata"
    with pytest.raises(ValueError):
        reg.validate_plugin_engine(FakeEngine("llamacpp"))
    reg.validate_plugin_engine(FakeEngine("strata"))
