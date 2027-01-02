"""A machine that lost its own network waits on its model; a backup that answers still takes over."""
import socket
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hermes_constants import get_hermes_home
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, _handler_for


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.parametrize("returns, answered_by, local", [(("main", "backup"), "main", False), (("backup",), "backup", False),
                                                         (("main", "backup"), "main", True)])
def test_an_offline_machine_waits_before_it_switches_to_the_backup(monkeypatch, returns, answered_by, local):
    """Neither provider's host accepts a connection. Once the network is back the main model answers, never
    having switched; when only the backup is back (the main provider really is down), the backup answers. A Local
    backup that is not running (``local``) changes none of it."""
    from run_agent import AIAgent
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    ports = {name: _free_port() for name in ("main", "backup")}
    # A backup named by its ``providers:`` entry: its address comes from config, not from the chain entry.
    (get_hermes_home() / "config.yaml").write_text(
        f"providers:\n  spare:\n    base_url: http://127.0.0.1:{ports['backup']}/v1\n    api_key: k\n"
        "    models: [m2]\nagent:\n  offline_wait_minutes: 1\n")
    monkeypatch.setattr("hermes_cli.local_runtime.detect.DEFAULT_PROBE_PORTS", (_free_port(), _free_port()))
    servers, statuses = [], []

    def on_status(kind, text=None):
        statuses.append(str(text))
        if "Waiting for network" in str(text) and not servers:
            for name in returns:
                fake = FakeLLMServer(aux=lambda _req, text=name: Text(text))  # a request without tools is an aux one
                server = ThreadingHTTPServer(("127.0.0.1", ports[name]), _handler_for(fake))
                servers.append(server)
                threading.Thread(target=server.serve_forever, daemon=True).start()

    with patch("tools.schemas.get_tool_definitions", return_value=[]), \
            patch("tools.schemas.check_toolset_requirements", return_value={}):
        agent = AIAgent(api_key="k", base_url=f"http://127.0.0.1:{ports['main']}/v1", model="m1", provider="custom",
                        fallback_model=[{"provider": "spare", "model": "m2"}, *([{"provider": "llamacpp", "model": "m3"}] * local)],
                        status_callback=on_status,
                        quiet_mode=True, skip_context_files=True, skip_memory=True)
    try:
        result = agent.run_conversation("hi")
        assert result["final_response"] == answered_by, statuses
        assert any("Model fallback" in s for s in statuses) is (answered_by == "backup")
    finally:
        agent.close()
        for server in servers:
            server.shutdown()
            server.server_close()


def test_a_backup_reached_through_its_stored_login_is_not_held_back(monkeypatch):
    """The login's own relay is the address the backup's client uses: its public endpoint being down is no outage."""
    import json

    from agent import turn_recovery_autorecover as ar
    from agent.error_classifier import classify_api_error
    from agent.turn_retry_state import TurnRetryState

    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("hermes_constants.OPENROUTER_BASE_URL", f"http://127.0.0.1:{_free_port()}/v1")
    parked = []
    monkeypatch.setattr(ar, "_await_hop", lambda *a, **k: parked.append(a) or {"action": "continue"})
    with socket.create_server(("127.0.0.1", 0)) as relay:
        (get_hermes_home() / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"openrouter": [{
            "id": "a", "label": "a", "auth_type": "api_key", "priority": 0, "source": "manual",
            "access_token": "sk-or-" + "f" * 24, "base_url": f"http://127.0.0.1:{relay.getsockname()[1]}/v1"}]}}))
        agent = SimpleNamespace(base_url=f"http://127.0.0.1:{_free_port()}/v1", _fallback_index=0, log_prefix="",
                                _fallback_chain=[{"provider": "openrouter", "model": "m2"}], is_interrupted=False,
                                _interrupt_requested=False, _current_streamed_assistant_text="",
                                _has_content_after_think_block=bool)
        error = ConnectionRefusedError("[Errno 111] Connection refused")
        held = ar.wait_for_network(agent, error, classify_api_error(error, provider="custom"), TurnRetryState(),
                                   messages=[], conversation_history=[], api_call_count=1, before_fallback=True)
    assert held is None and not parked


def test_the_local_server_hermes_runs_takes_over_from_a_custom_endpoint_that_is_down(monkeypatch):
    """``llamacpp`` is an alias of ``custom``, but its server is never the address of the main ``custom`` model."""
    from hermes_cli.local_runtime import endpoint
    from run_agent import AIAgent
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    main_url, statuses = f"http://127.0.0.1:{_free_port()}/v1", []
    (get_hermes_home() / "config.yaml").write_text(
        f"model:\n  provider: custom\n  base_url: {main_url}\n  default: m1\nagent:\n  offline_wait_minutes: 0.05\n")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler_for(FakeLLMServer(aux=lambda _req: Text("local"))))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(endpoint, "_state_endpoint",
                        lambda: {"base_url": f"http://127.0.0.1:{server.server_port}/v1", "api_key": ""})
    with patch("tools.schemas.get_tool_definitions", return_value=[]), \
            patch("tools.schemas.check_toolset_requirements", return_value={}):
        agent = AIAgent(api_key="k", base_url=main_url, model="m1", provider="custom",
                        fallback_model=[{"provider": "llamacpp", "model": "m2"}],
                        status_callback=lambda _kind, text=None: statuses.append(str(text)),
                        quiet_mode=True, skip_context_files=True, skip_memory=True)
    try:
        assert agent.run_conversation("hi")["final_response"] == "local", statuses
        assert not any("Waiting for network" in s for s in statuses), statuses
    finally:
        agent.close()
        server.shutdown()
        server.server_close()
