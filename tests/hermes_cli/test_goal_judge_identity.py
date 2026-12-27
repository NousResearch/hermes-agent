"""#176718: a judge model the user named is never replaced by the model doing the work. Real config and HTTP."""

import http.server
import json
import threading

import pytest

from hermes_cli.config import get_config_path
from hermes_cli.goals import judge_goal


@pytest.fixture
def endpoint():
    """Serves worker-A and judge-C (both say done); judge-B fails with 503."""
    asked = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
            asked.append(model)
            self.send_response(503 if model == "judge-B" else 200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            text = json.dumps({"verdict": "done", "reason": "looks finished"})
            self.wfile.write(json.dumps({"error": {"message": "down"}} if model == "judge-B" else {
                "id": "x", "object": "chat.completion", "created": 1, "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": "stop"}]}).encode())

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1", asked
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(("case", "expect_asked", "expect_verdict"), [
    ("down", ["judge-B"], "continue"),
    ("no-credentials", [], "continue"),
    ("listed-fallback", ["judge-B", "judge-C"], "done"),
    ("automatic", ["worker-A"], "done"),
])
def test_the_working_model_never_stands_in_for_a_named_judge(endpoint, monkeypatch, case, expect_asked, expect_verdict):
    url, asked = endpoint
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    route = {"provider": "custom", "base_url": url, "api_key": "k"}
    judge = {**route, "model": "judge-B"}
    auxiliary = {"transient_retries": 0, **{
        "down": {"goal_judge": judge},
        "no-credentials": {"goal_judge": {"provider": "openrouter", "model": "judge-B"}},
        "listed-fallback": {"goal_judge": {**judge, "fallback_chain": [{**route, "model": "judge-C"}]}},
        "automatic": {},
    }[case]}
    get_config_path().write_text(
        json.dumps({"model": {**route, "default": "worker-A"}, "auxiliary": auxiliary}), encoding="utf-8")

    verdict, _reason, _parse_failed, _wait, unavailable = judge_goal("ship it", "I shipped it.")
    assert (asked, verdict, unavailable) == (expect_asked, expect_verdict, expect_verdict != "done")
