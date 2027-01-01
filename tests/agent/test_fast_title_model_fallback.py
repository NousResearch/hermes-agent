"""``auxiliary.title_generation.prefer_fast_model``: a dead fast model must not leave chats unnamed while
the chat's own model works. Real HTTP server, real client and recovery ladder."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent.auxiliary_client import get_text_auxiliary_client
from agent.title_generator import generate_title

MAIN, FAST = "glm-5.3", "glm-4.5-flash"


@pytest.fixture
def provider(tmp_path, monkeypatch):
    asked: list[str] = []
    refusal = {"status": 404, "message": f"The model `{FAST}` does not exist"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._send(200, {"object": "list", "data": [{"id": MAIN}, {"id": FAST}]})

        def do_POST(self):
            model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
            asked.append(model)
            if model == FAST or refusal.get("both"):
                return self._send(refusal["status"], {"error": {"message": refusal["message"]}})
            self._send(200, {"id": "1", "object": "chat.completion", "created": 1, "model": model, "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": '{"title": "Kitchen tap repair", "needs_context": false}'}}]})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v4"
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(
        f"model: {{provider: zai, default: {MAIN}, base_url: '{url}'}}\n"
        "auxiliary: {title_generation: {prefer_fast_model: true}}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("GLM_API_KEY", "k-test")
    runtime = {"provider": "zai", "model": MAIN, "base_url": url, "api_key": "k-test", "api_mode": "chat_completions"}
    yield asked, refusal, runtime
    server.shutdown()
    server.server_close()


def test_dead_fast_model_lets_the_chat_model_name_the_chat(provider):
    asked, _refusal, runtime = provider
    assert generate_title("my kitchen tap drips all night", main_runtime=runtime) == "Kitchen tap repair"
    assert asked == [FAST, MAIN]


def test_an_account_out_of_money_is_not_asked_twice(provider):
    asked, refusal, runtime = provider
    refusal.update(status=402, message="Insufficient balance")
    assert generate_title("my kitchen tap drips all night", main_runtime=runtime) is None
    assert MAIN not in asked


def test_a_short_outage_of_both_models_leaves_the_provider_to_other_tasks(provider):
    asked, refusal, runtime = provider
    refusal.update(status=502, message="Bad gateway", both=True)
    assert generate_title("my kitchen tap drips all night", main_runtime=runtime) is None
    assert MAIN in asked
    client, model = get_text_auxiliary_client("compression", main_runtime=runtime)
    assert client is not None and model == MAIN
