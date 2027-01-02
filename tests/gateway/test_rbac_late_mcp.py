"""Late MCP adoption under RBAC (design §4, Req 7).

``adopt_late_connections`` may only adopt a server that connects after the build when
a verified subject's role names ``mcp-<server>``; otherwise the server is not adopted
and one WARNING is logged. An adopted server re-freezes the tool snapshot and
``valid_tool_names``. Without a ``toolset_rbac`` block behaviour stays as before.
"""

import logging
from types import SimpleNamespace

import pytest

from gateway.toolset_access import AccessSubject, load_policy_from_config
from hermes_constants import hermes_home_key
from tools.connectors import mcp as late_mcp
from tools.connectors.gateway.config import operation_session_key

LOGGER = "tools.connectors.mcp"
MEMBER = AccessSubject("telegram", "123", True, "messaging")
OWNER = AccessSubject("telegram", "999", True, "messaging")


def _config():
    return {
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["web"]},
            "subjects": {"telegram": {"999": "owner", "123": "member"}},
            "default_role": "member",
        }
    }


class _Attempt:
    def __init__(self, status="approved"):
        self._status = status

    def poll(self):
        return {"status": self._status}


def _agent(policy, subject, enabled=("web",)):
    return SimpleNamespace(
        session_id="s-late", enabled_toolsets=list(enabled), valid_tool_names={"web_search"},
        _toolset_policy=policy, _rbac_subject=subject,
    )


def _seed(session_id, names):
    key = (hermes_home_key(), operation_session_key(session_id))
    late_mcp._LATE_ATTEMPTS[key] = {name: _Attempt() for name in names}
    return key


@pytest.fixture(autouse=True)
def _cleanup_late_attempts():
    before = {k: dict(v) for k, v in late_mcp._LATE_ATTEMPTS.items()}
    yield
    for key in list(late_mcp._LATE_ATTEMPTS):
        if key not in before:
            late_mcp._LATE_ATTEMPTS.pop(key, None)


def _stub_refresh(monkeypatch, calls):
    from agent import tool_snapshot

    def fake_refresh(agent, quiet_mode=True):
        calls.append((agent, quiet_mode))
        agent.valid_tool_names = {*agent.valid_tool_names, "mcp__srv__search"}
        return {"mcp__srv__search"}

    monkeypatch.setattr(tool_snapshot, "refresh_agent_mcp_tools", fake_refresh)


def test_server_outside_role_is_not_adopted_and_warns(monkeypatch, caplog):
    policy = load_policy_from_config(_config())
    agent = _agent(policy, MEMBER)
    _seed("s-late", ["srv"])
    registered = []
    monkeypatch.setattr(late_mcp, "reconcile_and_register_server", lambda name: registered.append(name) or True)
    refresh_calls = []
    _stub_refresh(monkeypatch, refresh_calls)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        adopted = late_mcp.adopt_late_connections(agent)

    assert adopted == []
    assert registered == []
    assert agent.enabled_toolsets == ["web"]
    assert refresh_calls == []
    assert any("toolset_rbac deny" in r.getMessage() for r in caplog.records)


def test_unverified_subject_does_not_adopt(monkeypatch, caplog):
    policy = load_policy_from_config(_config())
    agent = _agent(policy, None)
    _seed("s-late", ["srv"])
    registered = []
    monkeypatch.setattr(late_mcp, "reconcile_and_register_server", lambda name: registered.append(name) or True)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        adopted = late_mcp.adopt_late_connections(agent)

    assert adopted == [] and registered == []
    assert any("no verified subject" in r.getMessage() for r in caplog.records)


def test_owner_wildcard_adopts_and_refreezes_snapshot(monkeypatch):
    policy = load_policy_from_config(_config())
    agent = _agent(policy, OWNER)
    _seed("s-late", ["srv"])
    monkeypatch.setattr(late_mcp, "reconcile_and_register_server", lambda name: True)
    refresh_calls = []
    _stub_refresh(monkeypatch, refresh_calls)

    adopted = late_mcp.adopt_late_connections(agent)

    assert adopted == ["srv"]
    assert agent.enabled_toolsets == ["web", "srv"]
    assert len(refresh_calls) == 1
    assert "mcp__srv__search" in agent.valid_tool_names


def test_no_policy_keeps_legacy_adoption(monkeypatch):
    agent = _agent(None, None)
    _seed("s-late", ["srv"])
    monkeypatch.setattr(late_mcp, "reconcile_and_register_server", lambda name: True)
    refresh_calls = []
    _stub_refresh(monkeypatch, refresh_calls)

    adopted = late_mcp.adopt_late_connections(agent)

    assert adopted == ["srv"]
    assert agent.enabled_toolsets == ["web", "srv"]
