"""An account whose Codex catalog answers slowly still gets its account-only models in the picker."""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tests.waiting import wait_until


def test_a_catalog_slower_than_the_picker_waits_lands_for_the_next_open(monkeypatch):
    from hermes_cli import codex_models
    from hermes_cli.models import cached_provider_model_ids

    answer = threading.Event()

    class Slow(BaseHTTPRequestHandler):
        def do_GET(self):
            answer.wait(30)
            body = json.dumps({"models": [{"slug": "gpt-6-astra", "priority": 0}]}).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass  # the picker's own request had already given up

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_port}/backend-api/codex"
        monkeypatch.setenv("HERMES_CODEX_BASE_URL", base)
        home = Path(os.environ["HERMES_HOME"])
        home.mkdir(parents=True, exist_ok=True)
        (home / "auth.json").write_text(json.dumps({"credential_pool": {"openai-codex": [
            {"id": "a", "source": "manual", "auth_type": "api_key", "access_token": "gateway-key", "base_url": base}]}}))
        token = codex_models.CATALOG_TIMEOUT.set(0.3)
        try:
            assert "gpt-6-astra" not in cached_provider_model_ids("openai-codex")
            answer.set()
            wait_until(lambda: "gpt-6-astra" in cached_provider_model_ids("openai-codex"), timeout=20)
        finally:
            codex_models.CATALOG_TIMEOUT.reset(token)
    finally:
        answer.set()
        server.shutdown()
