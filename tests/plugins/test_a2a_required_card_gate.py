"""A2A outbound signature enforcement when the peer card cannot be fetched."""

import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from jwt import algorithms

from plugins.platforms.a2a import protocol, security, tools


def test_required_card_fetch_failure_refuses_send(monkeypatch):
    """Requiring a signed card must fail closed before posting to the peer RPC URL."""
    public_key = ec.generate_private_key(ec.SECP256R1()).public_key()
    jwk = json.loads(algorithms.get_default_algorithms()["ES256"].to_jwk(public_key))
    jwk["kid"] = "trusted-peer"
    settings = {
        "A2A_TRUSTED_SIGNERS": json.dumps({"keys": [jwk]}),
        "A2A_REQUIRE_CARD_SIGNATURE": "true",
    }
    monkeypatch.setattr(security, "_startup_env", lambda name: settings.get(name, ""))

    def card_unavailable(*args, **kwargs):
        raise urllib.error.URLError("card endpoint unavailable")

    posted_urls = []

    def record_post(url, *args, **kwargs):
        posted_urls.append(url)
        return {"result": {}}

    monkeypatch.setattr(tools, "_fetch_card", card_unavailable)
    monkeypatch.setattr(tools, "_http_post_json", record_post)
    monkeypatch.setattr(security, "audit", lambda *args, **kwargs: None)
    monkeypatch.setattr(tools.protocol, "persist_message", lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="Agent Card rejected: the Agent Card could not be fetched"):
        tools._send_task("peer", {"url": "https://peer.example"}, "hello", "")
    assert "Agent Card rejected" in tools.a2a_get_task({"agent": "https://peer.example", "task_id": "t1"})
    assert posted_urls == []


class _UnsignedPeer(BaseHTTPRequestHandler):
    """A peer whose Agent Card carries no signature; records every message it is sent."""

    def _reply(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._reply({"name": "peer"})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.messages.append(protocol.extract_text(req["params"]))
        self._reply(protocol.jsonrpc_result(req["id"], protocol.send_message_response(
            protocol.build_task("t1", "ctx-peer", protocol.STATE_COMPLETED, "peer answer"))))

    def log_message(self, *_args):
        return


@pytest.fixture
def unsigned_peer(monkeypatch):
    for var in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _UnsignedPeer)
    server.messages = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("mode", ["all", "first", "best"])
@pytest.mark.parametrize("profile_requires_signature", [True, False])
def test_fan_out_runs_under_the_calling_profile(
        monkeypatch, tmp_path, unsigned_peer, profile_requires_signature, mode):
    """In a gateway serving several profiles, each fan-out call follows the calling profile's
    signature policy and logs to that profile's home, not the launch profile's."""
    from agent.runtime_scope import bind_state, scope_for_profile
    from agent.secret_scope import is_multiplex_active, set_multiplex_active

    launch, routed = tmp_path / "launch", tmp_path / "launch" / "profiles" / "routed"
    routed.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("A2A_REQUIRE_CARD_SIGNATURE", str(not profile_requires_signature).lower())
    (routed / ".env").write_text(f"A2A_REQUIRE_CARD_SIGNATURE={str(profile_requires_signature).lower()}\n")
    (routed / "config.yaml").write_text(json.dumps({"a2a_agents": {
        name: {"url": f"http://127.0.0.1:{unsigned_peer.server_port}", "capabilities": ["research"]}
        for name in ("one", "two")}}))

    previous = is_multiplex_active()
    set_multiplex_active(True)
    bound = bind_state(scope_for_profile(routed))
    try:
        out = tools.a2a_orchestrate({"capability": "research", "message": "hello", "mode": mode})
    finally:
        bound.reset()
        set_multiplex_active(previous)

    if profile_requires_signature:
        assert out.count("Agent Card rejected") == 2  # both peers
        assert unsigned_peer.messages == []
    else:
        assert "peer answer" in out
        assert unsigned_peer.messages
        assert mode != "all" or out.count("peer answer") == 2
        assert (routed / "a2a_audit.jsonl").exists()
        assert (routed / "a2a_conversations" / "ctx-peer.jsonl").exists()
    assert not (launch / "a2a_audit.jsonl").exists()
    assert not (launch / "a2a_conversations").exists()
