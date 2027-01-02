"""Tests for the local-endpoint probe disk L2 cache in agent/model_metadata.

Contract:
- only SUCCESSFUL probes are persisted (failures never pin a verdict);
- fresh disk entries serve cross-process (in-proc caches cleared);
- entries expire after _LOCAL_PROBE_DISK_TTL_SECONDS;
- corrupted cache files degrade to a miss;
- detect_local_server_type and query_ollama_num_ctx both use it.
"""

import json
import time
from unittest.mock import MagicMock, patch

import agent.model_metadata as MM


def _clear_in_proc():
    MM._endpoint_probe_path_cache.clear()
    MM._LOCAL_CTX_PROBE_CACHE.clear()


def _cache_file():
    return MM._local_probe_disk_cache_path()


class TestDiskHelpers:

    def test_expired_entry_is_miss(self):
        MM._local_probe_disk_put("server_type", "http://127.0.0.1:11434", "ollama")
        path = _cache_file()
        data = json.loads(path.read_text(encoding="utf-8"))
        for entry in data.values():
            entry["ts"] = time.time() - MM._LOCAL_PROBE_DISK_TTL_SECONDS - 1
        path.write_text(json.dumps(data), encoding="utf-8")
        assert MM._local_probe_disk_get("server_type", "http://127.0.0.1:11434") is None

    def test_corrupted_file_is_miss(self):
        path = _cache_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("not json{{{", encoding="utf-8")
        assert MM._local_probe_disk_get("server_type", "anything") is None
        # And put() recovers by rewriting cleanly
        MM._local_probe_disk_put("server_type", "k", "vllm")
        assert MM._local_probe_disk_get("server_type", "k") == "vllm"



class TestDetectLocalServerTypeDiskL2:
    def test_disk_hit_skips_http_entirely(self):
        _clear_in_proc()
        MM._local_probe_disk_put("server_type", "http://127.0.0.1:9999", "ollama")
        with patch("httpx.Client") as mock_client:
            result = MM.detect_local_server_type("http://127.0.0.1:9999/v1")
        assert result == "ollama"
        mock_client.assert_not_called()

    def test_successful_probe_persists_to_disk(self):
        _clear_in_proc()
        ok = MagicMock(status_code=200)
        ok.json.return_value = {"models": []}
        notfound = MagicMock(status_code=404, text="")

        def route(url, *a, **k):
            return ok if url.endswith("/api/tags") else notfound

        client = MagicMock()
        client.get.side_effect = route
        client.__enter__ = lambda s: client
        client.__exit__ = lambda s, *a: False
        with patch("httpx.Client", return_value=client):
            result = MM.detect_local_server_type("http://127.0.0.1:8888/v1")
        assert result == "ollama"
        assert MM._local_probe_disk_get("server_type", "http://127.0.0.1:8888") == "ollama"

    def test_failed_probe_not_persisted(self):
        _clear_in_proc()
        client = MagicMock()
        client.get.side_effect = Exception("connection refused")
        client.__enter__ = lambda s: client
        client.__exit__ = lambda s, *a: False
        with patch("httpx.Client", return_value=client):
            result = MM.detect_local_server_type("http://127.0.0.1:7777/v1")
        assert result is None
        assert MM._local_probe_disk_get("server_type", "http://127.0.0.1:7777") is None


class TestOllamaNumCtxDiskL2:
    def test_disk_hit_skips_api_show(self):
        _clear_in_proc()
        MM._local_probe_disk_put("server_type", "http://127.0.0.1:11434", "ollama")
        MM._local_probe_disk_put(
            "ollama_num_ctx", "http://127.0.0.1:11434|llama3", 131072
        )
        with patch("httpx.Client") as mock_client:
            ctx = MM.query_ollama_num_ctx("llama3", "http://127.0.0.1:11434/v1")
        assert ctx == 131072
        mock_client.assert_not_called()

    def test_successful_show_persists(self):
        _clear_in_proc()
        MM._local_probe_disk_put("server_type", "http://127.0.0.1:11434", "ollama")
        resp = MagicMock(status_code=200)
        resp.json.return_value = {
            "parameters": "",
            "model_info": {"llama.context_length": 8192},
        }
        client = MagicMock()
        client.post.return_value = resp
        client.__enter__ = lambda s: client
        client.__exit__ = lambda s, *a: False
        with patch("httpx.Client", return_value=client):
            ctx = MM.query_ollama_num_ctx("llama3", "http://127.0.0.1:11434/v1")
        assert ctx == 8192
        assert (
            MM._local_probe_disk_get("ollama_num_ctx", "http://127.0.0.1:11434|llama3")
            == 8192
        )


class TestDetectLocalServerTypeCredentialScope:
    """Server-type verdicts belong to the credential and headers that probed them (#181712)."""

    _MODEL = "synthetic-local-30b"

    @classmethod
    def _start_server(cls):
        import http.server
        import threading

        events: list[tuple[str, str]] = []
        model = cls._MODEL

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                bearer = self.headers.get("Authorization", "")
                route = self.headers.get("X-Route", "") or bearer
                kind = {
                    "Bearer lm-key": "lm",
                    "lm": "lm",
                    "Bearer llama-key": "llama",
                    "llama": "llama",
                }.get(route, "bad")
                events.append((kind, self.path))
                code, body = 404, {"error": "not found"}
                if kind == "bad":
                    code, body = 401, {"error": "unauthorized"}
                elif kind == "lm" and self.path == "/api/v1/models":
                    code, body = 200, {"models": [{
                        "key": model,
                        "id": model,
                        "loaded_instances": [{"config": {"context_length": 65536}}],
                    }]}
                elif kind == "llama" and self.path in ("/v1/props", "/props"):
                    code, body = 200, {"default_generation_settings": {"n_ctx": 131072}}
                elif self.path == "/v1/models":
                    code, body = 200, {"object": "list", "data": [{"id": model, "object": "model"}]}
                raw = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, thread, f"http://127.0.0.1:{server.server_port}/v1", events

    def test_failed_key_probe_does_not_suppress_native_context_after_correction(self, tmp_path, monkeypatch):
        _clear_in_proc()
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
        server, thread, url, events = self._start_server()
        try:
            assert MM.detect_local_server_type(url, api_key="bad-key") is None
            before = len(events)
            observed = MM.get_model_context_length(
                self._MODEL, base_url=url, api_key="lm-key", provider="custom", custom_providers=[],
            )
            assert observed == 65536
            assert ("lm", "/api/v1/models") in events[before:]
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_disk_cache_is_scoped_per_credential_across_processes(self, tmp_path, monkeypatch):
        import os
        import subprocess
        import sys

        _clear_in_proc()
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
        server, thread, url, events = self._start_server()
        try:
            assert MM.detect_local_server_type(url, api_key="lm-key") == "lm-studio"
            env = os.environ.copy()
            env["HERMES_HOME"] = str(tmp_path)
            env["NO_PROXY"] = "127.0.0.1,localhost"

            before_other = len(events)
            other = subprocess.run(
                [sys.executable, "-c",
                 "import sys; from agent.model_metadata import detect_local_server_type; "
                 "print(detect_local_server_type(sys.argv[1], api_key=sys.argv[2]))",
                 url, "llama-key"],
                capture_output=True, text=True, env=env, timeout=20, check=True,
            )
            assert other.stdout.strip().splitlines()[-1] == "llamacpp"
            assert events[before_other:]

            before_same = len(events)
            same = subprocess.run(
                [sys.executable, "-c",
                 "import sys; from agent.model_metadata import detect_local_server_type; "
                 "print(detect_local_server_type(sys.argv[1], api_key=sys.argv[2]))",
                 url, "lm-key"],
                capture_output=True, text=True, env=env, timeout=20, check=True,
            )
            assert same.stdout.strip().splitlines()[-1] == "lm-studio"
            assert events[before_same:] == []
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_configured_headers_and_probe_auth_scope_verdicts(self, tmp_path, monkeypatch):
        from agent.model_metadata_auth import ProbeAuth
        from hermes_cli.config import save_config

        _clear_in_proc()
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
        server, thread, url, events = self._start_server()
        try:
            save_config({"model": {"provider": "custom", "base_url": url, "default_headers": {"X-Route": "lm"}}})
            assert MM.detect_local_server_type(url) == "lm-studio"

            save_config({"model": {"provider": "custom", "base_url": url, "default_headers": {"X-Route": "llama"}}})
            before = len(events)
            assert MM.detect_local_server_type(url) == "llamacpp"
            assert any(kind == "llama" for kind, _path in events[before:])

            # Distinct ProbeAuth instances carrying identical auth reuse the cached verdict.
            auth_lm_1 = ProbeAuth("", {"X-Route": "lm"})
            auth_lm_2 = ProbeAuth("", {"X-Route": "lm"})
            before_reuse = len(events)
            assert MM.detect_local_server_type(url, api_key=auth_lm_1) == "lm-studio"
            after_first = len(events)
            assert MM.detect_local_server_type(url, api_key=auth_lm_2) == "lm-studio"
            assert len(events) == after_first
            assert after_first == before_reuse  # also matches the configured-header entry above
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
