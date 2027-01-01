"""Exercise the standalone exporter without a model download or a real user config."""
import json
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from hermes_cli.model_switch import _load_direct_aliases
from hermes_yaml import safe_load


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "shared_llama_aliases.py"


class SharedAliasesTest(unittest.TestCase):
    def run_export(self, payload, status=200):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append((self.path, self.headers.get("Authorization")))
                self.send_response(status)
                if status == 302:
                    self.send_header("Location", "/other")
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
            thread.start()
            try:
                result = subprocess.run(
                    [sys.executable, str(SCRIPT), "--port", str(server.server_port)],
                    capture_output=True, text=True, timeout=10, check=False,
                )
            finally:
                server.shutdown()
                thread.join(timeout=5)
        self.assertEqual(requests, [("/v1/models", None)])
        return result, f"http://127.0.0.1:{server.server_port}/v1"

    def test_preserves_model_ids_and_ignores_server_supplied_endpoints(self):
        result, url = self.run_export({"data": [
            {"id": "Org/Qwen.3", "base_url": "https://example.invalid"},
            {"id": "mini", "status": {"value": "unloaded"}},
            {"id": "mini"},
        ]})
        self.assertEqual(result.returncode, 0, result.stderr)
        config = safe_load(result.stdout)
        aliases = config["model_aliases"]
        self.assertEqual(_load_direct_aliases(config)["shared-org-qwen-3"].model, "Org/Qwen.3")
        self.assertEqual(sorted(aliases), ["shared-mini", "shared-org-qwen-3"])
        self.assertEqual(aliases["shared-org-qwen-3"], {
            "model": "Org/Qwen.3", "provider": "custom", "base_url": url, "api_key": "local-only",
        })

    def test_refuses_ambiguous_or_invalid_catalogs_without_partial_output(self):
        for data in ([], [{"id": "A/B"}, {"id": "a-b"}], [{"id": "ok"}, {}],
                     [{"id": "bad\nkey"}], [{"id": "..."}], None):
            with self.subTest(data=data):
                result, _ = self.run_export({"data": data})
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")

    def test_does_not_follow_redirects_or_request_credentials(self):
        for status in (302, 401):
            result, _ = self.run_export({}, status)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(str(status), result.stderr)
            self.assertEqual(result.stdout, "")
