"""Every ``config.get`` key the standalone backend serves answers within its declared wire contract.

The reply goes through the real dispatcher (``handle_request``), which validates it against
``contracts.ConfigGetResult``; the suite runs with the contracts strict, so a getter whose payload
the contract does not admit surfaces as ``ContractViolation`` here instead of a logged error in
production and a mistyped field in the generated client types.
"""

from __future__ import annotations

import json

import pytest

from tui_gateway import server
from tui_gateway.contracts import registry
from tui_gateway.methods_config import _CONFIG_GETTERS


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_hermes_home", tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    server._cfg_cache = server._cfg_sig = server._cfg_path = None
    yield tmp_path
    server._cfg_cache = server._cfg_sig = server._cfg_path = None


def _get(key):
    return server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "config.get", "params": {"key": key}})


def test_the_suite_runs_the_contracts_strict():
    assert registry.STRICT


@pytest.mark.parametrize("key", sorted(_CONFIG_GETTERS))
def test_every_getter_reply_satisfies_the_contract(home, key):
    reply = _get(key)
    if "error" in reply:  # a getter's own domain refusal (no provider configured, …) is not a result
        assert reply["error"]["code"] != -32603, reply
        return
    registry.METHODS["config.get"].result.model_validate(reply["result"])


@pytest.mark.parametrize("on", [True, False])
def test_daybreak_answers_a_boolean_the_contract_admits(home, on):
    (home / "config.yaml").write_text(json.dumps({"agent": {"daybreak": on}}))
    assert _get("daybreak")["result"] == {"value": on}
