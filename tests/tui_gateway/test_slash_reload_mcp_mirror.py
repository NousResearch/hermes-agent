"""``/reload mcp`` through ``slash.exec`` against a real HTTP MCP server and a real ``AIAgent``
(the ``reload_session`` fixture): the config on disk decides which servers exist, the gateway's MCP runtime
connects them, and the live agent's tool list shows what the reload reached.
"""

from __future__ import annotations

import pytest

from tests.tui_gateway.reload_mcp_fixtures import has_tool as _has_tool
from tests.tui_gateway.reload_mcp_fixtures import read_config as _config
from tests.tui_gateway.reload_mcp_fixtures import write_config as _write_config
from tui_gateway import server


def _slash(sid, command):
    return server._methods["slash.exec"]("rid", {"session_id": sid, "command": command})


@pytest.mark.parametrize(("command", "confirm"), [
    ("/reload mcp now", True), ("/reload mcp YES", True), ("/reload mcp approve", True), ("/reload mcp", False)])
def test_reload_mcp_connects_new_servers_and_refreshes_the_live_agent(reload_session, command, confirm):
    _write_config(servers=reload_session.servers, confirm=confirm)
    assert not _has_tool(reload_session.agent)

    response = _slash(reload_session.sid, command)

    assert "error" not in response, response
    assert _has_tool(reload_session.agent)
    assert reload_session.worker.commands == []


@pytest.mark.parametrize("command", ["/reload mcp", "/reload mcp later"])
def test_reload_mcp_without_consent_connects_nothing(reload_session, command):
    _write_config(servers=reload_session.servers, confirm=True)

    response = _slash(reload_session.sid, command)

    assert "/reload mcp now" in response["result"]["output"]
    assert not _has_tool(reload_session.agent)
    assert reload_session.worker.commands == []


def test_reload_mcp_always_persists_the_opt_out(reload_session):
    from agent.i18n import t

    _write_config(servers=reload_session.servers, confirm=True)

    response = _slash(reload_session.sid, "/reload mcp always")

    assert "error" not in response, response
    assert _config()["approvals"]["mcp_reload_confirm"] is False
    assert _has_tool(reload_session.agent)
    assert t("gateway.reload_mcp.always_followup") in response["result"]["output"]


def test_reload_mcp_always_whose_opt_out_did_not_land_does_not_claim_it(reload_session, monkeypatch):
    """``--ignore-user-config`` refuses config writes: the reload still runs, and the reply says the prompt
    stays on instead of claiming the opt-out."""
    from agent.i18n import t

    _write_config(servers=reload_session.servers, confirm=True)
    monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")

    response = _slash(reload_session.sid, "/reload mcp always")

    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG")
    assert _config()["approvals"]["mcp_reload_confirm"] is True
    assert t("gateway.reload_mcp.always_followup") not in response["result"]["output"]
    assert t("gateway.reload_mcp.always_save_failed") in response["result"]["output"]


def test_reload_env_still_runs_in_the_slash_worker(reload_session):
    _write_config(servers=reload_session.servers)

    response = _slash(reload_session.sid, "/reload env")

    assert reload_session.worker.commands == ["/reload env"]
    assert response["result"]["output"] == "worker output"
    assert not _has_tool(reload_session.agent)


def test_bare_reload_runs_reload_all_live_against_the_session_agent(reload_session):
    _write_config(servers=reload_session.servers, confirm=True)

    asked = _slash(reload_session.sid, "/reload")
    assert "/reload now" in asked["result"]["output"]
    assert not _has_tool(reload_session.agent)

    reloaded = _slash(reload_session.sid, "/reload now")
    assert "error" not in reloaded, reloaded
    assert _has_tool(reload_session.agent)
    assert reload_session.worker.commands == []


def test_reload_mcp_that_reached_no_server_says_so(reload_session):
    """Discovery logs a failed connect instead of raising, so the reload's own reply is where a user learns
    that nothing connected and which configured servers did not."""
    from agent.i18n import t

    reload_session.srv.stop()
    _write_config(servers={"broken": {"url": reload_session.srv.url, "trust": "full", "connect_timeout": 2}}, confirm=False)

    output = _slash(reload_session.sid, "/reload mcp")["result"]["output"]

    assert t("gateway.reload_mcp.none_connected") in output
    assert t("gateway.reload_mcp.not_connected", names="broken") in output


def test_reload_mcp_that_reached_some_servers_names_only_the_rest(reload_session):
    """A partial reload reloaded: it names what did not connect, never as a failed or empty reload."""
    from agent.i18n import t

    servers = {**reload_session.servers, "broken": {"url": "http://127.0.0.1:9/mcp", "trust": "full", "connect_timeout": 2}}
    _write_config(servers=servers, confirm=False)

    output = _slash(reload_session.sid, "/reload mcp")["result"]["output"]

    assert t("gateway.reload_mcp.not_connected", names="broken") in output
    assert t("gateway.reload_mcp.none_connected") not in output
    assert _has_tool(reload_session.agent)


@pytest.mark.parametrize("confirm", [True, False])
def test_reload_mcp_cancel_reloads_nothing(reload_session, confirm):
    """A typed cancel is a cancel, also with the prompt switched off."""
    from agent.i18n import t

    _write_config(servers=reload_session.servers, confirm=confirm)

    output = _slash(reload_session.sid, "/reload mcp cancel")["result"]["output"]

    assert output == t("gateway.reload_mcp.cancelled")
    assert not _has_tool(reload_session.agent)


def test_reload_mcp_reads_a_several_word_answer_whole(reload_session):
    """A locale's confirm word may be several words: Afrikaans "laat maar" is a cancel, "laat" alone is nothing."""
    from agent.i18n import t

    _write_config(servers=reload_session.servers, confirm=False, language="af")

    output = _slash(reload_session.sid, "/reload mcp laat maar")["result"]["output"]

    assert output == t("gateway.reload_mcp.cancelled")
    assert not _has_tool(reload_session.agent)


class _ComputeHost:
    """The compute-host child's side of ``reload.mcp``: one ack frame per request."""

    def __init__(self, ack):
        self.ack, self.request_ids = ack, []

    def reload_mcp(self, sid, *, request_id):
        self.request_ids.append(request_id)
        return self.ack


def _on_compute_host(monkeypatch, host):
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda *_a, **_k: True)
    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda *_a, **_k: host)


def test_compute_host_reload_mcp_uses_unique_request_ids_and_persists_always(monkeypatch, reload_session):
    _write_config(servers=reload_session.servers, confirm=True)
    host = _ComputeHost({"type": "reload_mcp.ack", "response": {"result": {"status": "reloaded"}}})
    _on_compute_host(monkeypatch, host)

    first, second = _slash(reload_session.sid, "/reload mcp now"), _slash(reload_session.sid, "/reload mcp always")

    assert "error" not in first and "error" not in second
    assert len(host.request_ids) == 2 and host.request_ids[0] != host.request_ids[1]
    assert _config()["approvals"]["mcp_reload_confirm"] is False
    assert reload_session.worker.commands == []


def test_compute_host_reload_mcp_error_ack_does_not_persist_always(monkeypatch, reload_session):
    _write_config(servers=reload_session.servers, confirm=True)
    _on_compute_host(monkeypatch, _ComputeHost({"type": "control.error", "message": "host disconnected"}))

    response = _slash(reload_session.sid, "/reload mcp always")

    assert "host disconnected" in response["result"]["output"]
    assert _config()["approvals"]["mcp_reload_confirm"] is True


def test_compute_host_reload_mcp_reports_what_the_host_did_not_connect(monkeypatch, reload_session):
    note = "⚠️ Did not connect: broken"
    _write_config(servers=reload_session.servers, confirm=False)
    _on_compute_host(monkeypatch, _ComputeHost({"type": "reload_mcp.ack", "response": {
        "result": {"status": "reloaded", "message": note, "unavailable": ["broken"]}}}))

    assert note in _slash(reload_session.sid, "/reload mcp")["result"]["output"]


def test_compute_host_reload_mcp_error_response_is_an_error(monkeypatch, reload_session):
    _write_config(servers=reload_session.servers, confirm=True)
    _on_compute_host(monkeypatch, _ComputeHost({"type": "reload_mcp.ack", "response": {
        "error": {"code": 5015, "message": "reload exploded"}}}))

    response = _slash(reload_session.sid, "/reload mcp always")

    assert "reload exploded" in response["result"]["output"]
    assert _config()["approvals"]["mcp_reload_confirm"] is True
