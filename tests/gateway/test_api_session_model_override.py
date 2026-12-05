"""An API turn must resolve its OWN session ``/model`` override.

``prepare_api_runtime`` resolved the runtime with ``gateway_session_key=None, session_id=None``.
Admission settings deliberately carry no session key (``_SETTING_KEYS``), and
``_select_agent_runtime`` looks the session ``/model`` override up BY that key, so the documented
"session ``/model`` override" tier was unreachable on every API turn: the session-persisted model
column outranked the override the caller had already applied in
``_resolve_session_agent_runtime``, and a session switched with ``/model`` kept serving its
previous model on the previous provider.
"""

import pytest

from gateway.session_api_turn import api_execution, prepare_api_runtime

# Built by concatenation on purpose: a literal written next to a ``*_key=`` argument name is a
# shape secret-redaction passes can rewrite, and a silently rewritten fixture is worse than none.
TURN_SESSION = "sess-" + "alpha"


class _StubAdapter:
    """Records what the runtime resolver was asked to resolve for.

    Stands in for the real precedence chain: the session override tier is only reachable when the
    resolver was handed a session key to look it up with.
    """

    _model_routes: dict = {}

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def _select_agent_runtime(self, runtime_kwargs, model, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("gateway_session_key") or kwargs.get("session_id"):
            return "override-model", {"model": "override-model"}, None, None
        return model, None, None, None


def _enter_api_execution(request, adapter):
    settings = {
        "requested_model": None,
        "requested_provider": None,
        "route": None,
        "session_model": "persisted-model",
        "confirmed_runtime_lock": False,
    }
    token = api_execution.set({"settings": settings, "adapter": adapter})
    request.addfinalizer(lambda: api_execution.reset(token))
    return adapter


def test_turn_session_reaches_the_runtime_resolver(request):
    adapter = _enter_api_execution(request, _StubAdapter())
    turn = {"gateway_session_key": TURN_SESSION, "session_id": TURN_SESSION}

    model, _ = prepare_api_runtime("global-model", {}, **turn)

    assert model == "override-model"
    assert adapter.calls[0]["gateway_session_key"] == TURN_SESSION
    assert adapter.calls[0]["session_id"] == TURN_SESSION


def test_caller_without_a_session_stays_session_less(request):
    """Backward compatibility: an omitted session resolves exactly as it did before."""
    adapter = _enter_api_execution(request, _StubAdapter())

    model, _ = prepare_api_runtime("global-model", {})

    assert model == "global-model"
    assert adapter.calls[0]["gateway_session_key"] is None
    assert adapter.calls[0]["session_id"] is None
