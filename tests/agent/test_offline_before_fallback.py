"""A machine that lost its own network waits on its model; a backup that answers still takes over."""
import socket
import threading
from http.server import ThreadingHTTPServer
from unittest.mock import patch

import pytest

from hermes_constants import get_hermes_home
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, _handler_for


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.parametrize("returns, answered_by", [(("main", "backup"), "main"), (("backup",), "backup")])
def test_an_offline_machine_waits_before_it_switches_to_the_backup(monkeypatch, returns, answered_by):
    """Neither provider's host accepts a connection. Once the network is back the main model answers, never
    having switched; when only the backup is back (the main provider really is down), the backup answers."""
    from run_agent import AIAgent
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    ports = {name: _free_port() for name in ("main", "backup")}
    # A backup named by its ``providers:`` entry: its address comes from config, not from the chain entry.
    (get_hermes_home() / "config.yaml").write_text(
        f"providers:\n  spare:\n    base_url: http://127.0.0.1:{ports['backup']}/v1\n    api_key: k\n"
        "    models: [m2]\nagent:\n  offline_wait_minutes: 1\n")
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
                        fallback_model=[{"provider": "spare", "model": "m2"}], status_callback=on_status,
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
