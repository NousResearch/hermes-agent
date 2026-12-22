"""A hosted app turned off for one agent (profile) is masked from that agent only.

The account's connections and portal policy are shared by every profile on it; the per-profile list
in ``tools.connectors.disabled_connectors`` is the layer that scopes an app to some agents."""

import json

import hermes_scope
import hermes_yaml as yaml
import pytest

from tools.connectors.gateway.names import parse_connector_name
from tools.connectors.managed import run_managed_action
from tools.connectors.targets import HostedTarget

from tools.connectors.gateway.client import ConnectorClient
from tools.connectors.gateway.files import execute_with_files
from tools.connectors.gateway.merge import partition_calls


class _Response:
    def __init__(self, body):
        self.status_code, self._body, self.text, self.headers = 200, body, json.dumps(body), {}

    def json(self):
        return self._body


class _Transport:
    def __init__(self, *bodies):
        self.bodies, self.sent = list(bodies), []

    def request(self, method, url, *, headers=None, json=None, timeout=None):
        self.sent.append(json)
        return _Response(self.bodies.pop(0))


class _Minting:
    """Records which apps a connect request asks the gateway to authorize."""

    def __init__(self):
        self.asked = []

    def list_connectors(self, **_):
        return []

    def connections(self, names, **_):
        self.asked.append(list(names))
        return {"results": []}


def _client(transport):
    return ConnectorClient(transport=transport, endpoint_resolver=lambda: "https://tool-gateway.test",
                           header_provider=lambda url: {"Authorization": "Bearer t"})


def _schema(connector, tool):
    return {"connector": connector, "tool": tool, "description": "", "inputSchema": {}}


def _profile(tmp_path, name, disabled):
    home = tmp_path / name
    home.mkdir()
    (home / "config.yaml").write_text(yaml.safe_dump({"tools": {"connectors": {"disabled_connectors": disabled}}}))
    return str(home)


def test_app_off_for_one_agent_is_hidden_and_refused_there_only(tmp_path):
    work, personal = _profile(tmp_path, "work", []), _profile(tmp_path, "personal", "GMail")  # a bare string too
    search = {"results": [{"index": 0, "useCase": "mail", "tools": ["GMAIL_SEND_EMAIL", "NOTION_SEARCH"],
                           "relatedTools": ["GMAIL_CREATE_DRAFT", "NOTION_CREATE_PAGE"],  # no schema returned
                           "connectors": ["gmail", "notion"]}],
              "schemas": {"GMAIL_SEND_EMAIL": _schema("gmail", "GMAIL_SEND_EMAIL"),
                          "NOTION_SEARCH": _schema("notion", "NOTION_SEARCH")},
              "connections": [{"connector": "gmail", "connected": True}, {"connector": "notion", "connected": True}]}
    plans = partition_calls([{"name": "connectors__gmail__SEND_EMAIL", "arguments": {}},
                             {"name": "connectors__notion__SEARCH", "arguments": {}}]).remote
    executed = {"result": {"successful": True, "data": {"ok": 1}}}
    listing = {"items": [{"connector": "gmail", "enabled": True, "connected": True},
                         {"connector": "notion", "enabled": True, "connected": True}]}

    with hermes_scope.push_state(home=personal):
        transport = _Transport(search, executed, listing)
        found = _client(transport).search([{"use_case": "mail"}])
        results = execute_with_files(_client(transport), list(plans), None)
        rows = _client(transport).list_connectors()
        connect = json.loads(run_managed_action("connect", [HostedTarget(name="gmail")], {},
                                                client_factory=lambda: _client(_Transport())))
        minted = _Minting()
        both = json.loads(run_managed_action("connect", [HostedTarget(name="gmail"), HostedTarget(name="notion")], {},
                                             client_factory=lambda: minted))
    assert list(found["schemas"]) == ["NOTION_SEARCH"]
    assert found["results"][0]["tools"] == ["NOTION_SEARCH"] and found["results"][0]["connectors"] == ["notion"]
    assert found["results"][0]["related_tools"] == ["NOTION_CREATE_PAGE"]
    assert "turned off for this agent" in connect["error"]
    assert minted.asked == [["notion"]] and both["turned_off_for_this_agent"]["connectors"] == ["gmail"]
    assert [row["connector"] for row in found["connections"]] == ["notion"]
    assert results[0]["error"]["code"] == "CONNECTOR_OFF_FOR_AGENT" and results[1]["error"] is None
    assert [body["call"]["connector"] for body in transport.sent[1:2]] == ["notion"]  # gmail never sent
    assert [row["enabled"] for row in rows] == [False, True]

    assert "hermes connectors" not in results[0]["error"]["hint"]  # never tells the agent how to undo it

    with hermes_scope.push_state(home=work):
        transport = _Transport(search, executed, executed)
        found = _client(transport).search([{"use_case": "mail"}])
        results = execute_with_files(_client(transport), list(plans), None)
    assert set(found["schemas"]) == {"GMAIL_SEND_EMAIL", "NOTION_SEARCH"}
    assert [r["error"] for r in results] == [None, None]
    assert [body["call"]["connector"] for body in transport.sent[1:]] == ["gmail", "notion"]


def test_desktop_app_switch_writes_this_agent_and_never_turns_it_off_account_wide(monkeypatch, tmp_path):
    from tools.connectors.portal import wire
    from tui_gateway import server

    member = {"mode": "deny", "disabledConnectors": ["slack"]}
    effective = {"version": 1, "revision": "r", "issuedAtMs": 1, "mode": "unrestricted"}
    writes = []

    class Portal:
        def __init__(self, **_):
            pass

        def require_authentication(self):
            pass

        def policy(self):
            return wire.ConnectorPolicyResponse.model_validate(
                {"layers": [{"kind": "member", "body": member, "revision": "01J0000000000000000000000A"}],
                 "effective": effective})

        def set_policy(self, body):
            writes.append(body)
            return wire.ConnectorPolicyWriteResponse.model_validate({"revision": "01J0000000000000000000000B",
                                                                    "effective": effective})

    monkeypatch.setattr("tools.connectors.portal.client.PortalConnectorClient", Portal)
    monkeypatch.setattr("tools.connectors.ensure_guest_identity", lambda: None)
    monkeypatch.setattr("tools.connectors.managed.ensure_guest_identity", lambda: None)
    monkeypatch.setattr("tools.connectors.connectors_available", lambda: True)
    home = _profile(tmp_path, "work", [])

    def switch(connector, enabled):
        with hermes_scope.push_state(home=home):
            reply = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "connectors.policy.set", "params": {
                "change": {"type": "connector", "connector": connector, "enabled": enabled},
                "expected_revision": "01J0000000000000000000000A"}})
        assert "result" in reply, reply
        return yaml.safe_load(open(f"{home}/config.yaml"))["tools"]["connectors"]["disabled_connectors"]

    assert switch("gmail", False) == ["gmail"] and writes == []  # off: this agent only
    assert switch("gmail", True) == [] and writes == []  # on: the account already allows it
    assert switch("slack", True) == [] and writes[0]["disabledConnectors"] == []  # lifts an older account-wide off

    # A failed lift leaves this agent's opt-out in place.
    switch("slack", False)
    monkeypatch.setattr(Portal, "set_policy", lambda self, body: (_ for _ in ()).throw(
        __import__("tools.connectors.gateway.errors", fromlist=["x"]).ToolGatewayError("down", code="HTTP_503")))
    with hermes_scope.push_state(home=home):
        reply = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "connectors.policy.set", "params": {
            "change": {"type": "connector", "connector": "slack", "enabled": True},
            "expected_revision": "01J0000000000000000000000A"}})
    assert "error" in reply
    assert yaml.safe_load(open(f"{home}/config.yaml"))["tools"]["connectors"]["disabled_connectors"] == ["slack"]


def test_switch_keeps_connectors_off_and_concurrent_switches_keep_every_entry(tmp_path):
    import threading

    from tools.connectors.gateway.config import load_config, set_connector_allowed

    home = tmp_path / "off"
    home.mkdir()
    (home / "config.yaml").write_text(yaml.safe_dump({"tools": {"connectors": False}}))
    with hermes_scope.push_state(home=str(home)):
        set_connector_allowed("gmail", False)
        assert load_config().enabled is False and load_config().disabled_connectors == {"gmail"}

    apps = [f"app{n}" for n in range(16)]

    def turn_off(app):
        with hermes_scope.push_state(home=str(home)):
            set_connector_allowed(app, False)

    threads = [threading.Thread(target=turn_off, args=(app,)) for app in apps]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    with hermes_scope.push_state(home=str(home)):
        assert load_config().disabled_connectors == {"gmail", *apps}


@pytest.mark.parametrize("name", ["connectors__ linear__LIST_TEAMS", "connectors__linear __LIST_TEAMS",
                                  "connectors__linear\t__LIST_TEAMS", "connectors__linear\n__LIST_TEAMS",
                                  "connectors__linear__ LIST_TEAMS", "connectors__\ufefflinear__LIST_TEAMS"])
def test_a_respelled_app_name_is_malformed_never_sent_past_the_off_check(name):
    # The gateway trims names, so a padded spelling of an off app would reach it past an exact-match check.
    assert parse_connector_name("connectors__linear__LIST_TEAMS") is not None
    planned = partition_calls([{"name": name, "arguments": {}}])
    assert list(planned.remote) == [] and planned.errors[0]["error"]["code"] == "TOOL_NOT_FOUND"
