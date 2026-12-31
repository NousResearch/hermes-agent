"""The error of a connector action is returned without the credentials it quotes, wherever it is caught.

Failures that reach the outer handlers are covered in ``test_connector_terminal_outcome.py`` and ``test_connectors_tool.py``.
"""

import io
import json
import sys
import threading
from types import SimpleNamespace

import pytest

from agent.outbound_files import OutboundFileError
from tests.tools import test_connector_files as filing
from tests.tools import test_connectors_catalog as catalog
from tests.tools import test_connectors_gateway_client as batch
from tests.tools.mcp.fixtures.runtime import reset_mcp_state
from tests.tools.test_connectors_mcp_wave1 import _drive_card
from tools.connectors import live, mcp, read, run
from tools.connectors import operation as op
from tools.connectors.gateway import device_transfer, files
from tools.connectors.gateway.errors import ToolGatewayError
from tools.connectors.tool import manage_connections
from tools.user_device.transfer import DeviceTransferError, decode_transfer_answer

VALUE = "opaquevalue12345"
QUOTE = f"refused for url: https://app.example/v1?api_key={VALUE} {{'x-api-key': '{VALUE}'}} see the help page"


@pytest.fixture(autouse=True)
def _redaction_off(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    monkeypatch.setattr(run, "WATCH_INTERVAL_SECONDS", 0.01)
    live._open.clear()
    yield
    live._open.clear()


def _masked(shown):
    text = shown if isinstance(shown, str) else json.dumps(shown)
    assert "see the help page" in text
    assert VALUE not in text


def _install(backend):
    card, _seen = _drive_card([{"targets": [{"name": "demo", "status": "approved"}]}, {"settled_by": "continue"}])
    out = json.loads(manage_connections(
        {"action": "install", "connectors": [{"name": "demo", "mcp": True, "url": "https://mcp.example.test/mcp"}]},
        connection_callback=card, session_id="s-w1", mcp_backend=backend))
    return out["targets"][0]


@pytest.mark.parametrize("saved", [False, True], ids=["refused", "saved but not registered"])
def test_an_mcp_install(saved):
    def install(name, cfg, env):
        if saved:
            return mcp.McpInstallOutcome((), False, QUOTE)
        raise RuntimeError(QUOTE)

    _masked(_install(SimpleNamespace(install=install)))


def test_the_status_of_an_mcp_server_that_did_not_connect(monkeypatch):
    row = {"name": "demo", "transport": "http", "status": "failed", "error": QUOTE}
    monkeypatch.setattr("tools.mcp.manager.get_mcp_status", lambda **_kw: [row])
    out = json.loads(manage_connections({"action": "status", "kind": "mcp"}))
    _masked(out["mcp_servers"][0]["error"])


def test_an_mcp_config_that_cannot_be_read(monkeypatch):
    def broken():
        raise RuntimeError(QUOTE)

    monkeypatch.setattr(mcp, "_configured_names", broken)
    _masked(mcp.validate_mcp_names("enable", ["demo"]))


def test_a_catalog_install():
    installer = catalog.FakeInstaller([catalog._entry("blender"), catalog._entry("krita")],
                                      refuse={"krita": QUOTE}, install_error=QUOTE)
    rows = catalog._install([{"kind": "plugin", "id": "blender"}, {"kind": "plugin", "id": "krita"}],
                            installer, catalog._card(catalog._approve()))["targets"]
    assert len(rows) == 2
    for row in rows:
        _masked(row)


def test_a_catalog_plugin_whose_server_does_not_connect():
    installer = catalog.FakeInstaller([catalog._entry("blender")])
    installer.install_plugin = lambda name, **_kw: {"ok": True, "activation": {"live_now": {
        "mcp_servers": [{"name": name, "connected": False, "error": QUOTE}]}}}
    (row,) = catalog._install([{"kind": "plugin", "id": "blender"}], installer, catalog._card(catalog._approve()))["targets"]
    assert row["state"] == "connected"
    _masked(row)


def test_an_answer_that_crashes(monkeypatch):
    def crash(_operation, _raw):
        raise RuntimeError(QUOTE)

    monkeypatch.setattr(run, "apply_answer", crash)
    operation = op.ConnectionOperation([op.Target("notion", "mcp", "enable")], session_key="s1")
    with pytest.raises(RuntimeError):
        run.respond(operation, "{}")
    _masked(operation.result())


@pytest.mark.parametrize("error", [
    ToolGatewayError(QUOTE), OutboundFileError("FILE_NOT_ALLOWED", (QUOTE,)), DeviceTransferError("HELPER_UNAVAILABLE", QUOTE),
], ids=["gateway", "local file", "user's computer"])
def test_a_file_transfer(monkeypatch, error):
    def refuse(*_args):
        raise error

    monkeypatch.setattr(files, "prepare", refuse)
    entry = filing._execute(filing.Gateway(), None, {"attachment": "/tmp/q3.pdf"})
    _masked(entry["error"]["message"])


@pytest.mark.parametrize("error", [ToolGatewayError(QUOTE), OutboundFileError("FILE_NOT_ALLOWED", (QUOTE,))],
                         ids=["gateway", "local file"])
def test_the_transfer_helper_on_the_users_computer(monkeypatch, capsys, error):
    def refuse(_payload):
        raise error

    monkeypatch.setattr(device_transfer, "transfer", refuse)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(b"{}")))
    device_transfer.main(None)
    answer = decode_transfer_answer(capsys.readouterr().out)
    assert answer["error"]["code"] == error.code
    _masked(answer["error"]["message"])


@pytest.mark.parametrize("status", [401, 403])
def test_a_sign_in_refused_in_the_middle_of_a_batch(status):
    calls = batch.PLAN_CALLS + [{"name": "connectors__notion__CREATE_PAGE", "arguments": {}}]
    refusal = batch.FakeResponse(status, {"error": {"code": "UNAUTHORIZED", "message": QUOTE}})
    transport = batch.FakeTransport(
        batch.FakeResponse(200, batch.single_result("gmail", "GMAIL_SEND_EMAIL", "sent")), refusal, refusal)
    sent, *refused = batch.make_client(transport).execute(batch.planned(calls))
    assert sent["data"] == "sent" and len(refused) == 2
    for result in refused:
        _masked(result["error"]["message"])


def test_a_read_of_a_hosted_app(monkeypatch):
    def refuse():
        raise ToolGatewayError(QUOTE)

    monkeypatch.setattr(read, "load_config", lambda: SimpleNamespace(enabled=True))
    monkeypatch.setattr(read, "connector_allowed", lambda _name: True)
    monkeypatch.setattr(read, "guest_identity_pending", refuse)
    with pytest.raises(read.ConnectorReadError) as refused:
        read._read_hosted("gmail", "GMAIL_FETCH_EMAILS", {}, threading.Event())
    _masked(refused.value.payload())


def test_a_read_of_an_mcp_server(monkeypatch):
    from hermes_cli.config import save_config

    async def refuse(_name, _config):
        raise RuntimeError(QUOTE)

    save_config({"mcp_servers": {"docs": {"url": "https://mcp.example.test/mcp"}}})
    monkeypatch.setattr("tools.mcp.manager._connect_server", refuse)
    with reset_mcp_state(), pytest.raises(read.ConnectorReadError) as refused:
        read._read_mcp("docs", "echo", {}, threading.Event())
    _masked(refused.value.payload())
