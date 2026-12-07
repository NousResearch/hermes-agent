"""Local-engine test doubles: a scriptable ``FakeEngine`` and a fixture that registers engines and
always restores the registry afterwards."""

from __future__ import annotations

import pytest

from agent import local_engine_registry as reg
from agent.local_engine import EngineAvailability, EngineEndpoint, EngineModel, EngineStatus, LocalEngine


class FakeEngine(LocalEngine):
    """Serves ``models`` (default: one model ``q``) at ``http://127.0.0.1:9``; ``ensure_ready`` records
    ``(model_id, budget_s)`` and raises ``error`` when set; ``eject`` records the id in ``ejected`` and
    raises ``eject_error`` when set; ``list_calls`` counts ``list_models`` calls; ``list_error`` makes
    ``list_models`` raise; ``actions`` records ``("start",)``, ``("stop",)``, ``("load", id)``;
    ``form`` is what ``add_model_form`` returns (``add_model`` then records into ``added``)."""

    def __init__(self, name="strata", api_key="k", models=None):
        self._name, self._api_key = name, api_key
        self._models = [EngineModel(id="q", display_name="Q")] if models is None else list(models)
        self.calls = []
        self.error = None
        self.ejected = []
        self.eject_error = None
        self.list_calls = 0
        self.list_error = None
        self.actions = []
        self.form = None
        self.added = []

    @property
    def name(self):
        return self._name

    @property
    def display_name(self):
        return self._name.title()

    def availability(self):
        return EngineAvailability(installed=True)

    def status(self):
        return EngineStatus(server_running=True)

    def list_models(self):
        self.list_calls += 1
        if self.list_error is not None:
            raise self.list_error
        return list(self._models)

    def ensure_ready(self, model_id, budget_s):
        self.calls.append((model_id, budget_s))
        if self.error is not None:
            raise self.error
        return EngineEndpoint("http://127.0.0.1:9", self._api_key)

    def load(self, model_id):
        self.actions.append(("load", model_id))
        return ""

    def eject(self, model_id):
        if self.eject_error is not None:
            raise self.eject_error
        self.ejected.append(model_id)
        return ""

    def start(self):
        self.actions.append(("start",))
        return ""

    def stop(self):
        self.actions.append(("stop",))
        return ""

    def add_model_form(self):
        return self.form

    def add_model(self, values):
        if self.form is None:
            return super().add_model(values)
        model = EngineModel(id=values["id"], display_name=values["id"])
        self.added.append(values)
        self._models.append(model)
        return model


@pytest.fixture
def register_local_engine():
    """``register_local_engine(engine) -> engine``; the registry is reset before and after the test."""
    reg._reset_for_tests()

    def register(engine):
        reg.register_provider(engine)
        return engine

    yield register
    reg._reset_for_tests()
