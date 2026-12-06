"""Every ``config.get`` key the standalone backend serves answers within its declared wire contract.

The reply goes through the real dispatcher (``handle_request``), which validates it against
``contracts.ConfigGetResult``; the suite runs with the contracts strict, so a getter whose payload
the contract does not admit surfaces as ``ContractViolation`` here instead of a logged error in
production and a mistyped field in the generated client types.
"""

from __future__ import annotations

import json

import pytest

from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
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


# The keys the native owner answers only for a live session (``fast`` / ``reasoning`` read its pin too). The
# standalone backend refuses the owner-only ones (``verbose`` / ``yolo`` / ``show_reasoning`` / ``service_tier``
# / ``voice``) with 4002: the TUI and Desktop read those only from a canonical owner.
_SESSION_KEYS = ("busy", "verbose", "yolo", "show_reasoning", "service_tier", "voice", "fast", "reasoning")


@pytest.fixture
def session_id(home, monkeypatch):
    db = storage_handle(home)
    monkeypatch.setattr(server, "_get_db", lambda: db)
    monkeypatch.setattr(server, "_resolve_model", lambda: "test-model")
    monkeypatch.setattr(server, "_start_agent_build", lambda *a, **k: None)  # no model to build against
    created = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "session.create",
                                     "params": {"cols": 80, "source": "desktop", "cwd": str(home)}})
    yield created["result"]["session_id"]
    server._sessions.pop(created["result"]["session_id"], None)


@pytest.mark.parametrize("key", sorted(set(_CONFIG_GETTERS) | set(_SESSION_KEYS)))
def test_every_session_scoped_reply_satisfies_the_contract(session_id, key):
    reply = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "config.get",
                                   "params": {"key": key, "session_id": session_id}})
    if "error" in reply:
        assert reply["error"]["code"] != -32603, reply
        return
    registry.METHODS["config.get"].result.model_validate(reply["result"])


@pytest.mark.parametrize("on", [True, False])
def test_daybreak_answers_a_boolean_the_contract_admits(home, on):
    (home / "config.yaml").write_text(json.dumps({"agent": {"daybreak": on}}))
    assert _get("daybreak")["result"] == {"value": on}
