"""A read pinned to one connection names it on the wire, and never falls back to the app's other account."""

import json

import pytest

from tools.connectors.gateway.client import ConnectorClient
from tools.connectors.gateway.errors import GatewayUnavailable
from tools.connectors.gateway.merge import PlannedCall


class _Transport:
    def __init__(self, *answers):
        self.answers, self.sent = list(answers), []

    def request(self, method, url, *, headers=None, json=None, timeout=None):
        self.sent.append(json)
        return self.answers.pop(0)


class _Response:
    def __init__(self, status, body):
        self.status_code, self._body, self.text, self.headers = status, body, json.dumps(body), {}

    def json(self):
        return self._body


def _client(*answers):
    transport = _Transport(*answers)
    return ConnectorClient(transport=transport, endpoint_resolver=lambda: "https://gw.example",
                           header_provider=lambda url: {"Authorization": "Bearer t"}), transport


@pytest.mark.parametrize("account", [None, "ca_1"])
def test_the_pin_is_sent_only_when_there_is_one(account):
    client, transport = _client(_Response(200, {"result": {"index": 0, "connector": "gmail", "tool": "T", "data": {}}}))
    client.execute([PlannedCall(0, "connectors__gmail__T", "gmail", "T", {}, account)])
    assert transport.sent[0]["call"] == {"connector": "gmail", "tool": "T", "arguments": {},
                                         **({"account": account} if account else {})}


def test_a_gateway_without_single_calls_is_never_asked_for_a_pinned_one():
    client, transport = _client(_Response(400, {"error": {"code": "invalid_request", "message": "tools is required"}}))
    client._execute_one = lambda *args, **kwargs: None  # what a gateway refusing the single-call form gives
    with pytest.raises(GatewayUnavailable):
        client.execute([PlannedCall(0, "connectors__gmail__T", "gmail", "T", {}, "ca_1")])
    assert transport.sent == []
