"""A connector call with arguments looks up the tool's input schema before it runs. That lookup's auth
failures keep the class an execute's have, so a script can tell a broken sign-in from an outage."""

import json
from types import SimpleNamespace

import pytest

from hermes_cli.connectors_cmd import cmd_connectors
from tools import calls as tool_calls
from tools.connectors import reads
from tools.connectors.gateway import files
from tools.connectors.gateway.bridge import run_remote
from tools.connectors.gateway.client import ConnectorClient
from tools.connectors.gateway.errors import GatewayAuthError
from tools.connectors.gateway.merge import CallTrace, partition_calls

ORIGIN = "https://connector-gateway.test"


def _signed_in(_url):
    return {"Authorization": "Bearer synthetic"}


def _signed_out(_url):
    return {}


def _refresh_dropped(_url):
    raise GatewayAuthError("could not refresh the sign-in", code="NO_TOKEN", status=401, retryable=True)


@pytest.mark.parametrize(("bearer", "status", "wire_code", "exit_status", "code"), [
    (_signed_in, 401, "UNAUTHORIZED", 3, "SIGN_IN_EXPIRED"),
    (_signed_in, 403, "TOKEN_EXPIRED", 3, "SIGN_IN_EXPIRED"),
    (_signed_out, None, None, 3, "SIGN_IN_EXPIRED"),
    (_signed_in, 403, "FORBIDDEN", 2, "TOOL_NOT_ALLOWED"),
    (_signed_in, 429, "RATE_LIMITED", 1, "RATE_LIMITED"),
    (_refresh_dropped, None, None, 1, "NO_TOKEN"),
])
def test_a_script_read_with_args_classes_a_failed_schema_lookup(monkeypatch, capsys, bearer, status, wire_code,
                                                                exit_status, code):
    sent: list[str] = []
    errors: list[dict] = []

    class Gateway:
        def request(self, _method, url, **_kw):
            sent.append(url.rsplit("/", 1)[-1])
            body = {"error": {"code": wire_code, "message": "refused"}}
            return SimpleNamespace(status_code=status, headers={}, json=lambda: body)

    def handle(name, args, **_ids):
        planned = partition_calls([{"name": name, "arguments": args}]).remote
        (entry,) = run_remote(planned, "call-1", availability=lambda: True, client_factory=lambda: ConnectorClient(
            transport=Gateway(), endpoint_resolver=lambda: ORIGIN, header_provider=bearer))
        errors.append(entry["error"])
        return json.dumps(entry)

    listing = SimpleNamespace(tools=[SimpleNamespace(slug="GMAIL_FETCH_EMAILS", facet="read")], stale=False)
    monkeypatch.setattr(files, "_FILE_INPUTS", {})
    monkeypatch.setattr(reads.gateway_config, "connectors_availability", lambda: reads.gateway_config.Availability(True))
    monkeypatch.setattr(reads.gateway_config, "guest_identity_pending", lambda: False)
    monkeypatch.setattr(reads.portal_client, "PortalConnectorClient", lambda: object())
    monkeypatch.setattr(reads.tools_cache, "read_tools", lambda *_a, **_kw: listing)
    monkeypatch.setattr(tool_calls, "handle_function_call", handle)
    args = SimpleNamespace(connectors_action="call", app="gmail", tool="GMAIL_FETCH_EMAILS", mcp=False, account=None,
                           call_args='{"max_results": 2}')

    assert cmd_connectors(args) == exit_status
    assert ("auth upgrade" in capsys.readouterr().err) == (exit_status == 3)
    assert [error["code"] for error in errors] == [code]
    assert errors[0]["hint"].startswith("Temporary failure") == (exit_status == 1)
    assert set(sent) == (set() if status is None else {"schemas"})  # the call itself was never sent


@pytest.mark.parametrize(("wire_code", "code"), [
    ("FILE_SECRET_DETECTED", "FILE_SECRET_DETECTED"),  # says what is wrong with the file: keep it
    ("PROVIDER_ERROR", "TOOL_NOT_ALLOWED"),  # reads as an outage; a 403 never is one
])
def test_a_403_keeps_only_a_code_that_already_names_the_users_problem(wire_code, code):
    error = files._prepare_failure(GatewayAuthError("refused", code=wire_code, status=403), CallTrace())["error"]
    assert (error["code"], error["family"]) == (code, "product")
