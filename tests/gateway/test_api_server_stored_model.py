"""The model an API session's next turn runs when its model column names a fallback (#152333)."""
from types import SimpleNamespace

import pytest

from gateway.session_api_turn import api_execution, prepare_api_runtime

ROUTE = {"provider": "anthropic", "model": "own", "fallback_active": True}


def _chosen(runtime, config, column, stored):
    chosen = {}
    adapter = SimpleNamespace(_model_routes={}, _select_agent_runtime=lambda runtime, model, **kw: (chosen.update(kw), 0, 0, 0))
    token = api_execution.set({"adapter": adapter, "settings": {"session_model": stored},
                               "row": SimpleNamespace(model=column, model_config=config)})
    try:
        prepare_api_runtime("default", runtime)
    finally:
        api_execution.reset(token)
    return chosen["session_model"]


@pytest.mark.parametrize("serving, config, column, expected", [
    # A fallback answered the last turn; the main provider serves this one.
    ("anthropic", {"gateway_runtime": ROUTE}, "backup", "own"),
    # The main login is still down (or the profile moved): the backup provider gets its own model, not the main one.
    ("openai", {"gateway_runtime": ROUTE}, "backup", "backup"),
    # A pick made after that turn wins over the older route, wherever it was stored.
    ("anthropic", {"gateway_runtime": ROUTE, "browser_model_lock": {"model": "picked"}}, "picked", "picked"),
    ("anthropic", {"gateway_runtime": ROUTE, "model": "picked"}, "picked", "picked"),
    # The last turn ran on the chat's own route.
    ("anthropic", {"gateway_runtime": {**ROUTE, "fallback_active": False}}, "column", "column"),
])
def test_a_fallback_turn_does_not_become_the_chats_model(serving, config, column, expected):
    assert _chosen({"provider": serving}, config, column, column) == expected


def test_a_message_queued_while_the_chat_recovered_follows_it():
    route = {**ROUTE, "fallback_active": False}
    assert _chosen({"provider": "anthropic"}, {"gateway_runtime": route}, "own", "backup") == "own"


@pytest.mark.parametrize("port, expected", [(9001, "own"), (9002, "backup")])
def test_two_unnamed_custom_endpoints_are_two_providers(port, expected):
    route = {**ROUTE, "provider": "custom", "base_url": "http://127.0.0.1:9001/v1"}
    runtime = {"provider": "custom", "base_url": f"http://127.0.0.1:{port}/v1/"}
    assert _chosen(runtime, {"gateway_runtime": route}, "backup", "backup") == expected
